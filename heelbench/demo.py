"""Manual demo sessions for the search fine-tune (a person drives the dog and talks; 12-18).

One Start / Stop on the bench dashboard records, into heelbench/demos/<stamp>-demo<n>/:
- path.jsonl + frames/   pose 2 Hz + a rider-back 1280 px photo every 1.5 s (demos/record.py)
- state.jsonl            pose, velocity (vx forward, vy left, wz turn), rpy, tight, brake, controller, 5 Hz
                         (demos/record_state.py)
- map/<t>.json           the hub's LiDAR map every MAP_EVERY_S (what the agent's map_image is drawn from)
- grid.jsonl             the hub's 8 m obstacle grid (floor / obstacle, what the wall finder reads) every 2 s
- audio.m4a              the Mac microphone: the driver explaining what he does and why (transcribed later)
- hub.log                the hub's log for the window: the pilot's app commands (tight, lens, zoom, light...)
- marks.jsonl            "mark" button presses (a moment worth a note: a line-up done, an item found)
- meta.json              start / stop wall-clock times (audio t = 0 at start_ts), note, item spots
Everything is aligned by wall-clock time.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import aiohttp

log = logging.getLogger("heelbench.demo")
ROOT = Path(__file__).resolve().parent.parent
DEMOS = Path(__file__).resolve().parent / "demos"
PY = sys.executable
HUB = "http://127.0.0.1:8766"
MAP_EVERY_S = 10.0
MIC = os.environ.get("HEELBENCH_MIC", "MacBook Pro Microphone")


def mics() -> list[str]:
    """The Mac's audio inputs, by name (ffmpeg avfoundation)."""
    r = subprocess.run(["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
                       capture_output=True, text=True)
    out, on = [], False
    for line in r.stderr.splitlines():
        if "audio devices" in line:
            on = True
            continue
        if on and "] [" in line:
            out.append(line.split("] ", 2)[-1].strip())
    return out


def mic_test(mic: str, seconds: float = 5.0) -> dict:
    """Record a few seconds from that mic and measure it: mean / max level in dB (speech close to the mic is about
    -30 / -5; under -45 mean is too quiet to transcribe well)."""
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", "-f", "avfoundation", "-i", f":{mic}", "-t", str(seconds),
                        "-af", "volumedetect", "-f", "null", "-"], capture_output=True, text=True, timeout=seconds + 15)
    mean = mx = None
    for line in r.stderr.splitlines():
        if "mean_volume" in line:
            mean = float(line.split(":")[-1].replace("dB", ""))
        if "max_volume" in line:
            mx = float(line.split(":")[-1].replace("dB", ""))
    if mean is None:
        return {"ok": False, "error": r.stderr[-300:]}
    verdict = "good" if mean > -35 else "quiet: get closer or talk louder" if mean > -48 else "too quiet / silent"
    return {"ok": True, "mic": mic, "mean_db": mean, "max_db": mx, "verdict": verdict}


class Demo:
    def __init__(self):
        self.dir: Path | None = None
        self.reset = False
        self.procs: dict[str, subprocess.Popen] = {}
        self.task: asyncio.Task | None = None
        self.t0 = 0.0
        self.n_today = 0
        self.audio_err: str | None = None

    def state(self) -> dict:
        if self.dir is None:
            return {"recording": False, "today": self.n_today}
        frames = len(list((self.dir / "frames").glob("*.jpg"))) if (self.dir / "frames").exists() else 0
        maps = len(list((self.dir / "map").glob("*.json"))) if (self.dir / "map").exists() else 0
        a = self.dir / "audio.m4a"
        return {"recording": True, "dir": self.dir.name, "elapsed_s": round(time.time() - self.t0, 1),
                "frames": frames, "maps": maps, "audio_kb": round(a.stat().st_size / 1024) if a.exists() else 0,
                "audio_err": self.audio_err, "today": self.n_today,
                "marks": sum(1 for _ in open(self.dir / "marks.jsonl")) if (self.dir / "marks.jsonl").exists() else 0}

    async def start(self, body: dict) -> dict:
        if self.dir is not None:
            return {"ok": False, "error": "already recording " + self.dir.name}
        self.n_today = len([d for d in DEMOS.glob(time.strftime("%Y%m%d") + "-*-demo*") if d.is_dir()
                            and "-part" not in d.name]) + 1
        cont = None
        if body.get("continue"):  # a second part of the last demo (phone died, battery swap): same map, no reset
            last = sorted((d for d in DEMOS.glob("*-demo*") if d.is_dir()), key=lambda d: d.stat().st_mtime)
            if not last:
                return {"ok": False, "error": "no earlier demo to continue"}
            base = last[-1].name.split("-part")[0]
            n = len(list(DEMOS.glob(base + "-part*"))) + 2
            d, cont = DEMOS / f"{base}-part{n}", base
            body = {**body, "fresh_map": False}
        else:
            d = DEMOS / f"{time.strftime('%Y%m%d-%H%M%S')}-demo{self.n_today}"
        self.reset = body.get("fresh_map", True) is not False
        if self.reset:  # start like an agent run: empty map + blank memory (the bench's own clean slate)
            from .run import post
            try:
                r = await asyncio.to_thread(post, "/bench/reset", {"cold": True, "watch": "off", "run": d.name})
            except Exception as e:
                return {"ok": False, "error": f"could not clear the hub map: {e}"}
            if isinstance(r, dict) and (r.get("ok") is False or r.get("error")):
                return {"ok": False, "error": f"could not clear the hub map: {r.get('error') or r.get('reason')}"}
            await asyncio.sleep(4.0)  # the planner restarts with the fresh map
        (d / "frames").mkdir(parents=True)
        (d / "map").mkdir()
        self.dir, self.t0, self.audio_err = d, time.time(), None
        self.mic = str(body.get("mic") or MIC)
        meta = {"start_ts": self.t0, "continues": cont, "fresh_map": self.reset, "note": str(body.get("note") or "")[:500], "light": body.get("light"),
                "items": body.get("items"), "mic": self.mic}
        (d / "meta.json").write_text(json.dumps(meta, indent=2))
        env = {**os.environ, "PYTHONPATH": str(ROOT)}
        self.procs["path"] = subprocess.Popen([PY, str(DEMOS / "record.py"), str(d)], cwd=ROOT, env=env,
                                              stdout=open(d / "rec.log", "w"), stderr=subprocess.STDOUT)
        self.procs["state"] = subprocess.Popen([PY, str(DEMOS / "record_state.py"), str(d)], cwd=ROOT, env=env,
                                               stdout=open(d / "state.log", "w"), stderr=subprocess.STDOUT)
        try:  # AAC mono 48 kHz 160k (16 kHz 64k sounded like a phone call, 12-18); -nostdin so a 'q' on stdin is the clean stop
            self.procs["audio"] = subprocess.Popen(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-f", "avfoundation", "-i", f":{self.mic}",
                 "-ac", "1", "-ar", "48000", "-c:a", "aac", "-b:a", "160k", str(d / "audio.m4a")],
                stdout=open(d / "audio.log", "w"), stderr=subprocess.STDOUT)
        except OSError as e:
            self.audio_err = f"no audio: {e}"
        self.task = asyncio.create_task(self._maps())
        log.info("demo recording -> %s", d)
        await asyncio.sleep(2.0)
        a = self.procs.get("audio")
        if a is not None and a.poll() is not None:
            self.audio_err = ("microphone did not start: " + (d / "audio.log").read_text()[-300:]
                              + " (macOS: allow Terminal to use the microphone in System Settings > Privacy)")
        return {"ok": True, "dir": d.name, "audio_err": self.audio_err}

    async def _maps(self) -> None:
        async with aiohttp.ClientSession() as s:
            while self.dir is not None:
                d = self.dir
                t = round(time.time(), 1)
                try:
                    async with s.get(f"{HUB}/map/cloud?max=80000", timeout=aiohttp.ClientTimeout(total=15)) as r:
                        if r.status == 200:
                            (d / "map" / f"{t}.json").write_bytes(await r.read())
                except Exception:
                    log.warning("demo map snapshot failed", exc_info=True)
                await asyncio.sleep(MAP_EVERY_S)

    def mark(self, body: dict) -> dict:
        if self.dir is None:
            return {"ok": False, "error": "not recording"}
        rec = {"ts": round(time.time(), 2), "t": round(time.time() - self.t0, 1), "what": str(body.get("what") or "mark")[:200]}
        with open(self.dir / "marks.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        return {"ok": True, **rec}

    async def stop(self, body: dict) -> dict:
        if self.dir is None:
            return {"ok": False, "error": "not recording"}
        d = self.dir
        (d / "STOP").touch()
        a = self.procs.get("audio")
        if a is not None and a.poll() is None:
            a.send_signal(signal.SIGINT)  # ffmpeg writes the file trailer on SIGINT
        self.dir = None
        if self.task:
            self.task.cancel()
        for name, p in self.procs.items():
            for _ in range(40):
                if p.poll() is not None:
                    break
                await asyncio.sleep(0.1)
            if p.poll() is None:
                p.terminate()
        self.procs = {}
        if self.reset:
            from .run import post
            try:
                await asyncio.to_thread(post, "/bench/end", {})
            except Exception:
                log.warning("demo: /bench/end failed", exc_info=True)
        try:  # the hub's log for this window: the pilot's app commands (tight, lens, zoom, light, actions, goals)
            t0, t1 = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.t0)), time.strftime("%Y-%m-%d %H:%M:%S")
            with open(ROOT / "go2hub" / "captures" / "live.log", errors="ignore") as f, open(d / "hub.log", "w") as out:
                for line in f:
                    if t0 <= line[:19] <= t1:
                        out.write(line)
        except OSError:
            log.warning("demo: hub log not copied", exc_info=True)
        meta = json.loads((d / "meta.json").read_text())
        meta.update(stop_ts=time.time(), keep=body.get("keep", True), stop_note=str(body.get("note") or "")[:500])
        (d / "meta.json").write_text(json.dumps(meta, indent=2))
        (d / "STOP").unlink(missing_ok=True)
        log.info("demo stopped: %s (%.0f s)", d.name, meta["stop_ts"] - meta["start_ts"])
        return {"ok": True, "dir": d.name, "seconds": round(meta["stop_ts"] - meta["start_ts"])}
