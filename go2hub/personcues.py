"""Live person cues from the cameras ON the dog (go2live 12-13).

12-13 10:17: a Watch rule sent the dog to the back yard; a person walked behind it, past the rider phone's backward
camera, and the agent never knew: nothing looked for people in the dog's own frames. Now, while an agent task is
armed, the hub runs a person detector on the newest frame of each dog-mounted camera (the dog's front camera
"dog", the rider phone's "rider-back" (looks forward) and "rider-front" (looks BACKWARD)) and pushes the running
task a cue:

  hub -> agent  {"t":"agent_cue", kind:"person", camera, src, ts, conf, box [x0,y0,x1,y1], w, h,
                 bearing_deg (from the dog's heading, + = left), heading_deg (odom, where to face), range_m
                 (rough, from the box height), range_kind ("height" | "cut_off": box touches the frame edge, so the
                 person is closer than range_m), x, y (odom, rough), frame (memory id, label "person"), fresh
                 (the first cue from this camera in FRESH_S), n (detections merged into this cue), pose}

Env: GO2HUB_CUES=off (no detector), GO2HUB_CUE_HZ, GO2HUB_CUE_NOTE_S, GO2HUB_CUE_CONF, GO2HUB_CUE_DETECT_URL.
Detector: Watch's D-FINE-N (POST <watch>/api/detect, its own model instance), so the hub loads no model. Watch off
= no cues (logged once per minute). Rates: each camera's newest frame is detected at most DET_HZ times a second
while a task runs (nothing runs without a task); a cue per camera at most every NOTE_S, detections in between are
merged into the next one (latest box, count n). Every cue's frame goes into the camera memory with label
"person" (timeline / memory_search find it).

Scene backfill: when a task arms, the dog / rider memory frames of the last BACKFILL_MIN (20) min with no label
(newest first, at most BACKFILL_MAX 300) go through the same detector; people get label "person" + a desc, every
frame `scanned` (never twice). It runs in the background: the task never waits for it. Hits newer than the task's
newest live cue reach the agent as they are found, at most every BACKFILL_NOTE_S: {"t":"agent_cue",
kind:"backfill_hit", window_min, hits:[{frame, src, t, conf, bearing_deg, range_m, x, y}] (newest first, <= 5), more};
at the end one {"t":"agent_cue", kind:"backfill", window_min, checked, n, newest: hit | null, summary}.

Geometry is a pinhole guess, all UNVERIFIED: the dog camera 70 deg wide; rider lenses by hfov_deg in the camera
meta, else wide 69, ultrawide 106, tele 26 deg on the long side, divided by the zoom; a portrait frame gets the
short side. Range = PERSON_H * f / box height (a seated or partly hidden person reads farther than they are).
"""
from __future__ import annotations

import asyncio
import logging
import math
import os
import time

log = logging.getLogger("go2hub.cues")

DET_HZ = float(os.environ.get("GO2HUB_CUE_HZ", "3"))  # detector runs per camera per second while a task runs
NOTE_S = float(os.environ.get("GO2HUB_CUE_NOTE_S", "5"))  # one cue per camera at most this often (bursts merged)
FRESH_S = 15.0  # no cue from this camera for this long = the next one is "fresh" (it may pause a drive)
MIN_CONF = float(os.environ.get("GO2HUB_CUE_CONF", "0.6"))
# go2escape 12-13: a bin, a bin wheel and a blue barrel each made a cue from ONE detection (n 1). A cue now needs the
# person in two consecutive checks of the same camera within PERSIST_S, in about the same place (box centre within
# SAME_FRAC of the frame width, height within x1.7): ~0.3 s more latency at 3 Hz. Single-frame hits are logged.
PERSIST_S = 1.2
SAME_FRAC = 0.15
MIN_BOX_FRAC = 0.04  # box height below this fraction of the frame: too small to trust
PERSON_H = 1.7  # m
BACKFILL_MIN = float(os.environ.get("GO2HUB_CUE_BACKFILL_MIN", "20"))  # task start: scan this far back
BACKFILL_MAX = int(os.environ.get("GO2HUB_CUE_BACKFILL_MAX", "300"))  # newest frames first, at most this many
BACKFILL_NOTE_S = 5.0  # backfill hits reach the agent at most this often (merged, newest first)
DOG_HFOV = 70.0
LENS_HFOV = {"wide": 69.0, "ultrawide": 106.0, "tele": 26.0, "front": 70.0}  # long side, UNVERIFIED


def _same(a, b, w: int) -> bool:
    """Two person boxes in consecutive checks are the same thing: centre within SAME_FRAC of the width, similar height."""
    ca, cb = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2), ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    ha, hb = max(1.0, a[3] - a[1]), max(1.0, b[3] - b[1])
    return math.hypot(ca[0] - cb[0], ca[1] - cb[1]) <= SAME_FRAC * w and 1 / 1.7 <= ha / hb <= 1.7


def hfov_of(src: str, w: int, h: int, mount: dict | None = None) -> float:
    """Horizontal FOV in degrees of a frame w x h from this source."""
    if src == "dog":
        return DOG_HFOV
    m = mount or {}
    if isinstance(m.get("hfov_deg"), (int, float)) and m["hfov_deg"] > 0:
        long_fov = float(m["hfov_deg"])
    else:
        lens = "front" if src.endswith("front") else (m.get("lens") or "wide")
        long_fov = LENS_HFOV.get(lens, 69.0)
    zoom = float(m.get("zoom") or 1.0) if isinstance(m.get("zoom"), (int, float)) else 1.0
    half = math.atan(math.tan(math.radians(long_fov) / 2) / max(zoom, 1.0))
    if h > w:  # portrait: the long side is vertical
        half = math.atan(math.tan(half) * w / h)
    return math.degrees(2 * half)


def geometry(box, w: int, h: int, hfov_deg: float, yaw_off: float, pose: dict | None) -> dict:
    """Bearing from the dog's heading (+ = left), odom heading to face, rough range and odom x, y of a person box."""
    x0, y0, x1, y1 = box
    f = (w / 2) / math.tan(math.radians(hfov_deg) / 2)
    cam_bearing = math.degrees(math.atan2(w / 2 - (x0 + x1) / 2, f))
    bearing = math.degrees(math.remainder(math.radians(cam_bearing) + yaw_off, 2 * math.pi))
    bh = max(1.0, y1 - y0)
    rng = PERSON_H * f / bh
    cut = y0 <= 0.01 * h or y1 >= 0.99 * h
    out = {"bearing_deg": round(bearing), "range_m": round(rng, 1), "range_kind": "cut_off" if cut else "height"}
    if pose is not None:
        a = float(pose["yaw"]) + math.radians(bearing)
        out["heading_deg"] = round(math.degrees(math.remainder(a, 2 * math.pi)))
        out["x"] = round(float(pose["x"]) + rng * math.cos(a), 1)
        out["y"] = round(float(pose["y"]) + rng * math.sin(a), 1)
    return out


class PersonCues:
    def __init__(self, hub, detect=None):
        self.hub = hub
        self.detect = detect or self._watch_detect  # async (jpeg) -> (w, h, [{label, conf, box}]) | None
        self.latest: dict[str, tuple] = {}  # src -> (mono t, jpeg, pose, yaw_off, mount, camera name)
        self.last_det: dict[str, float] = {}  # src -> mono t of the last detector run
        self.last_note: dict[str, float] = {}  # src -> mono t of the last cue sent
        self.pending: dict[str, dict] = {}  # src -> the newest unsent detection (+ count)
        self.cand: dict[str, tuple] = {}  # src -> (mono t, box, w, h, confirmed): the last check's person box
        self.task: asyncio.Task | None = None
        self.bf_task: asyncio.Task | None = None  # scene backfill at task start
        self.last_cue_t = 0.0  # epoch of the newest live cue sent in this task (backfill hits older than it: label only)
        self.wake = asyncio.Event()
        self.stats = {"runs": 0, "persons": 0, "cues": 0, "errors": 0, "last_ms": None}
        self._err_t = 0.0
        self._session = None

    def enabled(self) -> bool:
        """GO2HUB_CUES=off turns the Watch detector off (tests); an injected detector always runs."""
        return os.environ.get("GO2HUB_CUES", "on") != "off" or \
            getattr(self.detect, "__func__", None) is not PersonCues._watch_detect

    def bench_off(self) -> bool:
        """heelbench run with Watch off (find-items, lock-up): no person cues. 12-17: a covered grill kept coming
        in as a "person" mid-search; a benchmark has no people to watch for."""
        b = getattr(self.hub, "bench", None) or {}
        return b.get("watch") == "off"

    def active(self) -> bool:
        a = getattr(self.hub, "agent", None)
        return bool(a is not None and a.cid and a.armed and self.enabled() and not self.bench_off())

    def feed(self, src: str, jpeg: bytes, yaw_off: float = 0.0, mount: dict | None = None, name: str | None = None):
        """Loop side, every frame of a dog-mounted camera: keep the newest one while a task runs (cheap)."""
        if not self.active() or not jpeg:
            return
        pose, _ = self.hub.current_pose()
        self.latest[src] = (time.monotonic(), jpeg, dict(pose), yaw_off, mount, name)
        if self.task is None or self.task.done():
            self.task = asyncio.get_running_loop().create_task(self.run())
        self.wake.set()

    def summary(self) -> dict:
        return dict(self.stats)

    async def close(self) -> None:
        for tk in (self.task, self.bf_task):
            if tk is not None:
                tk.cancel()
        if self._session is not None and not self._session.closed:
            await self._session.close()

    def task_started(self) -> None:
        """A new agent task armed: scan the recent dog / rider memory frames for people (scene backfill)."""
        if not self.enabled() or self.bench_off() or getattr(self.hub, "memory", None) is None:
            return
        if self.bf_task is not None and not self.bf_task.done():
            self.bf_task.cancel()
        self.last_cue_t = 0.0
        # background, never on the task's critical path: the agent starts working at once
        self.bf_task = asyncio.get_running_loop().create_task(self._backfill())

    async def _backfill(self) -> None:
        mem, hub = self.hub.memory, self.hub
        t0 = time.monotonic()
        try:
            cands = await mem._run(lambda: mem.scan_candidates(time.time() - BACKFILL_MIN * 60, BACKFILL_MAX))
            hits, checked, pend, sent_t = [], 0, [], -1e9

            def push(final=False):
                nonlocal pend, sent_t
                a = hub.agent
                news = [h for h in pend if h["t"] > self.last_cue_t]  # a newer live cue already says more
                if news and a.cid and a.armed:
                    hub._push(a.cid, {"t": "agent_cue", "kind": "backfill_hit", "window_min": BACKFILL_MIN,
                                      "hits": news[:5], "more": max(0, len(news) - 5)})
                    sent_t = time.monotonic()
                pend = []
            for c in cands:
                if not self.active():
                    break
                j = await mem._run(lambda c=c: mem.frame_bytes(c["id"]))
                if not j:
                    continue
                try:
                    res = await self.detect(j)
                except Exception as e:
                    log.warning("backfill stopped: detector unavailable (%s)", e)
                    break
                checked += 1
                self.stats["backfill"] = self.stats.get("backfill", 0) + 1
                label = desc = None
                if res:
                    w, h, boxes = res
                    people = [b for b in boxes if b.get("label") == "person" and float(b.get("conf") or 0) >= MIN_CONF
                              and (b["box"][3] - b["box"][1]) >= MIN_BOX_FRAC * h]
                    if people:
                        b = max(people, key=lambda b: (b["box"][3] - b["box"][1]) * float(b["conf"]))
                        # the record's yaw is the camera's (rider front already + pi): bearing from the dog adds it back
                        g = geometry(b["box"], w, h, hfov_of(c["src"], w, h, c.get("mount")), 0.0, c["pose"])
                        if c["src"] == "rider-front":
                            g["bearing_deg"] = round(math.degrees(math.remainder(math.radians(g["bearing_deg"] + 180),
                                                                                 2 * math.pi)))
                        label = "person"
                        desc = (f"person (backfill detector {float(b['conf']):.2f}), bearing {g['bearing_deg']} deg from "
                                f"the dog's heading, ~{g['range_m']} m")
                        hit = {"frame": c["id"], "src": c["src"], "t": c["t"], "conf": round(float(b["conf"]), 2),
                               **{k: g.get(k) for k in ("bearing_deg", "range_m", "x", "y")}}
                        hits.append(hit)
                        pend.append(hit)
                await mem._run(lambda c=c, label=label, desc=desc: mem.mark_scanned(c["id"], label, desc))
                if pend and time.monotonic() - sent_t >= BACKFILL_NOTE_S:
                    push()
            log.info("scene backfill: %d/%d frames checked, %d with a person, %.1f s", checked, len(cands), len(hits),
                     time.monotonic() - t0)
            if pend:
                push()
            a = hub.agent
            if checked and a.cid and a.armed:
                newest = hits[0] if hits else None
                hub._push(a.cid, {"t": "agent_cue", "kind": "backfill", "window_min": BACKFILL_MIN, "checked": checked,
                                  "n": len(hits), "newest": newest, "summary": f"{len(hits)} of {checked}"})
        except asyncio.CancelledError:
            raise
        except Exception:
            log.warning("scene backfill failed", exc_info=True)

    # detector ----------------------------------------------------------------------------------------
    def _url(self) -> str:
        if os.environ.get("GO2HUB_CUE_DETECT_URL"):
            return os.environ["GO2HUB_CUE_DETECT_URL"]
        wp = getattr(getattr(self.hub, "watch_proc", None), "watch_port", None) or 8790
        return f"http://127.0.0.1:{wp}/api/detect?labels=person&min_conf={MIN_CONF}"

    async def _watch_detect(self, jpeg: bytes):
        import aiohttp
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        async with self._session.post(self._url(), data=jpeg, timeout=aiohttp.ClientTimeout(total=5)) as r:
            if r.status != 200:
                raise RuntimeError(f"detect HTTP {r.status}")
            d = await r.json()
        return d["w"], d["h"], d.get("boxes") or []

    # loop --------------------------------------------------------------------------------------------
    async def run(self) -> None:
        """Detect while a task is armed; ends (and drops everything) when it is not."""
        try:
            while self.active():
                due = [s for s, v in self.latest.items()
                       if v[0] > self.last_det.get(s, -1e9) and time.monotonic() - self.last_det.get(s, -1e9) >= 1 / DET_HZ]
                for src in sorted(due, key=lambda s: self.last_det.get(s, -1e9)):
                    if not self.active():
                        break
                    await self._one(src)
                await self._flush()
                if not due:
                    self.wake.clear()
                    try:
                        await asyncio.wait_for(self.wake.wait(), 0.25)
                    except asyncio.TimeoutError:
                        pass
        finally:
            self.latest.clear()
            self.pending.clear()
            self.cand.clear()

    async def _one(self, src: str) -> None:
        t, jpeg, pose, yaw_off, mount, name = self.latest[src]
        self.last_det[src] = time.monotonic()
        t0 = time.monotonic()
        try:
            res = await self.detect(jpeg)
        except Exception as e:
            self.stats["errors"] += 1
            if time.monotonic() - self._err_t > 60:
                self._err_t = time.monotonic()
                log.warning("person detector unavailable (%s): no live cues from the dog's cameras", e)
            await asyncio.sleep(1.0)
            return
        self.stats["runs"] += 1
        self.stats["last_ms"] = round((time.monotonic() - t0) * 1e3)
        if not res:
            return
        w, h, boxes = res
        people = [b for b in boxes if b.get("label") == "person" and float(b.get("conf") or 0) >= MIN_CONF
                  and (b["box"][3] - b["box"][1]) >= MIN_BOX_FRAC * h]
        now = time.monotonic()
        c = self.cand.pop(src, None)
        if not people:
            if c is not None and not c[4]:
                self.stats["rejected"] = self.stats.get("rejected", 0) + 1
                log.info("single-frame person hit on %s rejected (box %s, not seen again)", src, [round(v) for v in c[1]])
            return
        b = max(people, key=lambda b: (b["box"][3] - b["box"][1]) * float(b["conf"]))  # the nearest / surest
        ok = c is not None and now - c[0] <= PERSIST_S and _same(c[1], b["box"], w)
        self.cand[src] = (now, b["box"], w, h, ok)
        if not ok:
            log.info("person hit on %s held for a second look (conf %.2f, box %s)", src, float(b["conf"]),
                     [round(v) for v in b["box"]])
            return
        self.stats["persons"] += 1
        g = geometry(b["box"], w, h, hfov_of(src, w, h, mount), yaw_off, pose)
        prev = self.pending.get(src)
        self.pending[src] = {"src": src, "camera": name or src, "ts": time.time() - (time.monotonic() - t),
                             "conf": round(float(b["conf"]), 2), "box": [round(v) for v in b["box"]], "w": w, "h": h,
                             "people": len(people), "n": (prev["n"] + 1) if prev else 1, "jpeg": jpeg, "pose": pose,
                             "yaw_off": yaw_off, "mount": mount, **g}

    async def _flush(self) -> None:
        now = time.monotonic()
        for src in list(self.pending):
            if now - self.last_note.get(src, -1e9) < NOTE_S:
                continue
            cue = self.pending.pop(src)
            fresh = now - self.last_note.get(src, -1e9) >= FRESH_S
            self.last_note[src] = now
            await self._send(cue, fresh)

    async def _send(self, cue: dict, fresh: bool) -> None:
        hub = self.hub
        a = hub.agent
        jpeg, pose, yaw_off, mount = cue.pop("jpeg"), cue.pop("pose"), cue.pop("yaw_off"), cue.pop("mount")
        fid = None
        mem = getattr(hub, "memory", None)
        if mem is not None:
            desc = (f"person (dog-camera detector {cue['conf']:.2f}), bearing {cue['bearing_deg']} deg from the dog's "
                    f"heading, ~{cue['range_m']} m")
            try:
                fid = await mem.add_labelled(jpeg, pose, src=cue["src"], yaw_off=yaw_off, mount=mount, label="person",
                                             desc=desc)
            except Exception:
                log.warning("cue frame not stored", exc_info=True)
        if not (a.cid and a.armed):
            return
        cue.update(t="agent_cue", kind="person", frame=fid, fresh=fresh,
                   pose={k: round(float(pose[k]), 3) for k in ("x", "y", "yaw")})
        self.stats["cues"] += 1
        self.last_cue_t = max(self.last_cue_t, float(cue.get("ts") or 0))
        log.info("person cue %s: conf %.2f bearing %s range %s (%s) frame %s fresh %s n %s", cue["src"], cue["conf"],
                 cue["bearing_deg"], cue["range_m"], cue["range_kind"], fid, fresh, cue["n"])
        hub._push(a.cid, cue)
