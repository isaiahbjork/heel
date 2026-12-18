"""Heelbench dashboard: run the benchmark from a web page.

    .venv-cam/bin/python -m heelbench.server        # http://<mac>:8800/

New run -> reset checklist (seeded gate states) -> Start (clears the running hub via /bench/reset, sends the task once,
no follow-ups) -> live agent log, timer, tokens, cost, dog + back yard video -> Score (photos + per-gate questions) ->
run.json in heelbench/runs/<run>/. The hub keeps running the whole time; the operator keeps the phone controls.
"""
from __future__ import annotations

import asyncio
import json
import math
import logging
import random
import shutil
import time
from pathlib import Path

import aiohttp
from aiohttp import web

from .demo import MIC, Demo, mic_test, mics
from .run import (AGENT_LOG, ITEM_KEYS, LIVE_LOG, PORT as HUB_PORT, ROOT, RUNS, STATE_TEXT, STATES, TASKS, cost, git_hash,
                  health, post)

log = logging.getLogger("heelbench")
HERE = Path(__file__).resolve().parent
PORT = 8800
MODELS = ("claude-opus-5-5", "claude-fable-5-2", "google/gemini-helium", "thinkingmachines/inkling-2-mini", "thinkingmachines/inkling-2-small")
EFFORTS = ("low", "medium", "high", "xhigh", "max")
CFG = HERE / "runs" / "config.json"


def pair_code() -> str | None:
    from go2hub.pairing import CODE_PATH
    try:
        return CODE_PATH.read_text().strip() or None
    except OSError:
        return None


def get_json(path: str):
    import urllib.request
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{HUB_PORT}{path}", timeout=3) as r:
            return json.loads(r.read())
    except Exception:
        return None


class _Aborted(Exception):
    pass


class Bench:
    def __init__(self):
        self.phase = "idle"  # idle | setup | starting | running | scoring
        self.run: dict | None = None
        self.events: list[dict] = []
        self.stop = asyncio.Event()
        self.task: asyncio.Task | None = None
        self.msg = ""
        try:
            self.cfg = json.loads(CFG.read_text())
        except Exception:
            self.cfg = {"gates": ["gate"], "limit_min": 15, "start": "white tape (right front foot)", "effort": "medium",
                        "model": "claude-opus-5-5"}

    def save_cfg(self):
        CFG.parent.mkdir(parents=True, exist_ok=True)
        CFG.write_text(json.dumps(self.cfg, indent=1))

    # --- phases -------------------------------------------------------------------------------------------------
    def new(self, body: dict):
        if self.phase in ("starting", "running"):
            raise web.HTTPConflict(text="a run is in progress")
        gates = [g.strip() for g in str(body.get("gates") or ",".join(self.cfg["gates"])).split(",") if g.strip()]
        self.cfg.update(gates=gates, limit_min=float(body.get("limit_min") or self.cfg["limit_min"]))
        if body.get("model") in MODELS:
            self.cfg["model"] = body["model"]
        if body.get("effort") in EFFORTS:
            self.cfg["effort"] = body["effort"]
        if body.get("task") == "find_items":
            gates = []
        self.save_cfg()
        seed = int(body["seed"]) if str(body.get("seed") or "").strip() else random.randrange(1_000_000)
        task = "find_items" if body.get("task") == "find_items" else "lockup"
        lim = float(self.cfg["limit_min"])
        text = TASKS[task] + f" You have {lim:g} minutes."
        rid = time.strftime("%Y%m%d-%H%M%S") + f"-{task}-s{seed}"
        if task == "find_items":
            truth = {name: {"placed": True} for name in ITEM_KEYS}  # both are in the yard
            truth_text = {name: "in the yard" for name in ITEM_KEYS}
            gates = []
        else:
            truth = {g: "closed_locked" for g in gates}  # the operator picks each gate's state on the setup screen
            truth_text = {g: STATE_TEXT[st] for g, st in truth.items()}
        text = f"{text} You have {float(self.cfg['limit_min']):g} min."  # the agent sees its clock (12-17)
        self.run = {"run": rid, "task": task, "task_text": text, "seed": seed, "truth": truth,
                    "truth_text": truth_text,
                    "setup": {"model": self.cfg["model"], "effort": self.cfg["effort"], "map": "cold",
                              "harness": git_hash(), "start": self.cfg["start"], "watch": "off",
                              "limit_min": self.cfg["limit_min"], "blank_memory": True},
                    "conditions": {}, "result": None}
        self.events = []
        self.phase = "setup"
        self.msg = ""

    async def start(self, body: dict):
        if self.phase != "setup" or not self.run:
            raise web.HTTPConflict(text="make a new run first")
        pick = body.get("truth") or {}
        for g in self.run["truth"]:
            if pick.get(g) in STATES:
                self.run["truth"][g] = pick[g]
        if self.run["task"] != "find_items":
            self.run["truth_text"] = {g: STATE_TEXT[v] for g, v in self.run["truth"].items()}
        self.run["conditions"] = {"battery_start": body.get("battery") or (health() or {}).get("battery_pct"),
                                  "phone_battery_start": (health() or {}).get("rider_battery_pct"),
                                  "light": body.get("light") or "day", "notes": body.get("notes") or None,
                                  "time": time.strftime("%Y-%m-%d %H:%M")}
        self.phase = "starting"
        self.stop = asyncio.Event()
        self.task = asyncio.create_task(self._go())

    async def _go(self):
        r = self.run
        d = RUNS / r["run"]
        d.mkdir(parents=True, exist_ok=True)
        off = {p.name: (p.stat().st_size if p.exists() else 0) for p in (LIVE_LOG, AGENT_LOG)}
        res = {"end": None, "answer": None, "usage": None, "calls": None, "operator_stop": False, "timeout": False}
        aborted = False
        try:
            self.msg = "clearing the hub (new map, blank memory, DimOS + agent restart)"
            rr = await asyncio.to_thread(post, "/bench/reset", {"cold": True, "watch": "off", "run": r["run"]})
            if not rr.get("ok"):
                self.msg = f"reset refused: {rr.get('reason')}"
                self.phase = "setup"
                return
            await asyncio.sleep(3)
            t0w, ready = time.time(), False
            while time.time() - t0w < 240:  # DimOS planner + agent must both be connected before the task goes out
                h = await asyncio.to_thread(health) or {}
                b = await asyncio.to_thread(get_json, "/bench") or {}
                dm = h.get("dimos") if isinstance(h.get("dimos"), dict) else {}
                if h.get("link") and dm.get("running") and b.get("planner_connected") and b.get("agent_connected"):
                    ready = True
                    break
                if self.stop.is_set():
                    raise _Aborted()
                self.msg = ("waiting: " + ", ".join(x for x, ok in (("dog link", h.get("link")),
                                                                   ("DimOS planner", b.get("planner_connected")),
                                                                   ("agent", b.get("agent_connected"))) if not ok))
                await asyncio.sleep(1)
            if not ready:
                self.msg = "not started: " + self.msg
                self.phase = "setup"
                return
            await asyncio.sleep(3)  # let the planner's first status reach the agent
            if self.stop.is_set():
                raise _Aborted()
            while True:  # a latched Stop / Kill in the app would cancel the task at once
                if self.stop.is_set():
                    raise _Aborted()
                h = await asyncio.to_thread(health) or {}
                if not (h.get("stop") or h.get("estop") or h.get("fallen")):
                    break
                self.msg = "Stop is latched in the app: clear it on the phone and the run starts"
                await asyncio.sleep(1)
            self.phase = "running"
            self.msg = ""
            res = await self._drive(d, r)
        except _Aborted:
            # Operator stop before the task went out: no task, no run, nothing counted (12-15)
            aborted = True
        except Exception as e:
            log.exception("run failed")
            self.msg = f"runner error: {e}"
        finally:
            if aborted:
                await asyncio.to_thread(post, "/bench/end", {})
                shutil.rmtree(d, ignore_errors=True)
                self.phase, self.msg, self.events, self.run = "idle", "Stopped before the task was sent: nothing ran, nothing counted.", [], None
                return
            await asyncio.to_thread(post, "/bench/end", {})
            sess = ROOT / "go2hub" / "memory" / "session"
            if sess.exists():
                await asyncio.to_thread(shutil.copytree, sess, d / "memory", dirs_exist_ok=True)
            evd = ROOT / "go2hub" / "memory" / "evidence" / f"bench-{r['run']}"
            if evd.exists():
                await asyncio.to_thread(shutil.copytree, evd, d / "evidence", dirs_exist_ok=True)
            try:  # the LiDAR map as it stood at the end (the next run's reset wipes it): for replay and review
                async with aiohttp.ClientSession() as cs:
                    async with cs.get(f"http://127.0.0.1:{HUB_PORT}/map/cloud?max=200000",
                                      timeout=aiohttp.ClientTimeout(total=20)) as resp:
                        if resp.status == 200:
                            (d / "map_cloud.json").write_bytes(await resp.read())
            except Exception:
                logging.getLogger("heelbench").warning("map cloud not saved", exc_info=True)
            for p in (LIVE_LOG, AGENT_LOG):
                if p.exists():
                    with open(p, "rb") as f:
                        f.seek(off[p.name])
                        (d / f"{p.stem}.log").write_bytes(f.read())
            if not res.get("usage") and (d / "agent.log").exists():
                import ast
                import re
                hits = re.findall(r"usage (\{[^}]*\})", (d / "agent.log").read_text(errors="ignore"))
                if hits:
                    try:
                        res["usage"] = ast.literal_eval(hits[-1])
                    except Exception:
                        pass
            res["cost_usd"] = cost(res.get("usage"), (r.get("setup") or {}).get("model"))
            r["result"] = res
            (d / "run.json").write_text(json.dumps(r, indent=2))
            if self.phase in ("running", "starting"):
                self.phase = "scoring"

    async def _drive(self, d: Path, r: dict, adopt_t0: float | None = None) -> dict:
        out = {"end": None, "answer": None, "usage": None, "calls": None, "operator_stop": False, "timeout": False}
        tid = f"bench-{r['run']}"
        limit_s = float(r["setup"]["limit_min"]) * 60
        ev = open(d / "events.jsonl", "a")
        path = open(d / "path.jsonl", "a")
        last_pose = 0.0
        t0 = adopt_t0 or time.time()
        r["t0"] = t0
        live = asyncio.create_task(self._live_cost(r, adopt_t0 is None))
        try:
            return await self._drive_ws(d, r, out, tid, limit_s, ev, path, last_pose, t0, adopt_t0)
        finally:
            live.cancel()

    async def _live_cost(self, r: dict, from_now: bool) -> None:
        """Live tokens / cost / calls from the agent's per-call log lines ("call N: in X cache_read Y cache_write Z
        out W"); the hub does not pass the agent's running cost on (12-15: the cost tile stayed empty)."""
        import re
        pat = re.compile(r"call (\d+): in (\d+) cache_read (\d+) cache_write (\d+) out (\d+)")
        tag = f"bench-{r['run']}"
        try:
            off = AGENT_LOG.stat().st_size  # calls from here on are this run's (a reattached run: since reattach)
        except OSError:
            off = 0
        u = {"input": 0, "cache_read": 0, "cache_write": 0, "output": 0}
        calls, mine = 0, True
        while True:
            try:
                with open(AGENT_LOG, "rb") as f:
                    f.seek(off)
                    chunk = f.read().decode(errors="ignore")
                    off = f.tell()
                for line in chunk.splitlines():
                    if tag in line:
                        mine = True
                    if not mine:
                        continue
                    m = pat.search(line)
                    if m:
                        calls = int(m.group(1))
                        for k, v in zip(("input", "cache_read", "cache_write", "output"), m.groups()[1:]):
                            u[k] += int(v)
                r["live_usage"] = dict(u)
                r["live"] = {"cost_usd": cost(u, (r.get("setup") or {}).get("model")) or 0.0, "calls": calls}
            except OSError:
                pass
            await asyncio.sleep(1.5)

    async def _drive_ws(self, d, r, out, tid, limit_s, ev, path, last_pose, t0, adopt_t0):
        async with aiohttp.ClientSession() as s:
            async with s.ws_connect(f"ws://127.0.0.1:{HUB_PORT}/ws", heartbeat=10, max_msg_size=0) as ws:
                await ws.send_json({"t": "hello", "name": "heelbench", "role": "pilot", "lite": True, "code": pair_code()})
                await asyncio.sleep(1.0)
                if adopt_t0 is None:
                    await ws.send_json({"t": "agent_task", "text": r["task_text"], "id": tid, "chat": tid,
                                       "model": r["setup"]["model"], "effort": r["setup"]["effort"],
                                       "profile": "search" if r.get("task") == "find_items" else ""})
                    self.events.append({"rel_s": 0, "kind": "task", "text": r["task_text"]})
                cancel, cancel_at = False, None
                while True:
                    if self.stop.is_set() and not cancel:
                        out["operator_stop"] = True
                        await ws.send_json({"t": "agent_cancel", "id": tid})
                        cancel, cancel_at = True, time.time()
                    if time.time() - t0 > limit_s and not cancel:
                        out["timeout"] = True
                        await ws.send_json({"t": "agent_cancel", "id": tid})
                        cancel, cancel_at = True, time.time()
                        self.events.append({"rel_s": round(time.time() - t0, 1), "kind": "limit", "text": "time limit: stopped"})
                    if cancel and cancel_at and time.time() - cancel_at > 10:
                        # the agent can drop a cancel without an end event (stopped before its first model call):
                        # never hang the run on it (12-15: Operator stop left the run "running")
                        out["end"] = out["end"] or "cancelled"
                        self.events.append({"rel_s": round(time.time() - t0, 1), "kind": "cancelled",
                                            "text": "stopped (no end event from the agent within 10 s)"})
                        break
                    try:
                        msg = await ws.receive(timeout=1.0)
                    except asyncio.TimeoutError:
                        continue
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                            self.events.append({"rel_s": round(time.time() - t0, 1), "kind": "error", "text": "hub connection lost"})
                            break
                        continue
                    try:
                        m = json.loads(msg.data)
                    except Exception:
                        continue
                    t = m.get("t", "")
                    now = time.time()
                    if t.startswith("agent"):
                        if t == "agent_frame":
                            m = {k: v for k, v in m.items() if k != "jpeg"}
                        ev.write(json.dumps({"ts": now, "rel_s": round(now - t0, 2), **m}) + "\n")
                        ev.flush()
                        if t == "agent_status" and isinstance(m.get("usage"), dict):
                            r["live_usage"] = m.get("usage")
                        if t == "agent_status":
                            for k in ("cost_usd", "calls", "step"):
                                if k in m:
                                    r.setdefault("live", {})[k] = m[k]
                        if t == "agent_event" and (m.get("id") == tid or m.get("chat") == tid):
                            k, txt = m.get("kind"), str(m.get("text") or "")
                            if k == "tool" and not txt and m.get("phase") == "result":
                                k, txt = "result", f"{m.get('tool')}: {'ok' if m.get('ok', True) else 'error'}" + \
                                    (f" (frames {', '.join(map(str, m['frames']))})" if m.get("frames") else "")
                            self.events.append({"rel_s": round(now - t0, 1), "kind": k, "text": txt[:1500]})
                            if k in ("done", "failed", "cancelled"):
                                out.update(end=k, answer=txt, usage=m.get("usage"), calls=m.get("calls"))
                                break
                    elif now - last_pose >= 1.0 and t in ("state", "telemetry", "odom", "pose"):
                        path.write(json.dumps({"ts": now, "rel_s": round(now - t0, 2), **{k: v for k, v in m.items() if k in ("t", "pose", "x", "y", "yaw", "odom", "battery_pct", "map_pose")}}) + "\n")
                        last_pose = now
        out["elapsed_s"] = round(time.time() - t0, 1)
        return out

    async def adopt(self) -> bool:
        """Reattach to a bench task the agent is still running after a dashboard restart (12-15: the dashboard was
        restarted mid-run and the operator lost the live log and Operator stop). Backfills the run's saved events,
        then listens live; the agent's own task clock gives t0. The run is marked interrupted."""
        if self.phase in ("starting", "running"):
            return False
        st = None
        try:
            async with aiohttp.ClientSession() as s:
                async with s.ws_connect(f"ws://127.0.0.1:{HUB_PORT}/ws", heartbeat=10) as ws:
                    await ws.send_json({"t": "hello", "name": "heelbench-probe", "role": "viewer", "lite": True})
                    end = time.time() + 20
                    while time.time() < end:
                        try:
                            msg = await ws.receive(timeout=1.0)
                        except asyncio.TimeoutError:
                            continue
                        if msg.type != aiohttp.WSMsgType.TEXT:
                            break
                        m = json.loads(msg.data)
                        if m.get("t") == "agent_status" and m.get("status") == "working":
                            st = m
                            break
                        if m.get("t") == "agent_event" and str(m.get("id") or "").startswith("bench-"):
                            st = {"id": m["id"]}  # the agent only pushes status on change; its events name the task
                            break
        except Exception:
            return False
        tid = str((st or {}).get("id") or "")
        if not tid.startswith("bench-") or not (RUNS / tid[6:] / "run.json").exists():
            return False
        d = RUNS / tid[6:]
        r = json.loads((d / "run.json").read_text())
        r["result"] = None
        r["interrupted"] = "dashboard restarted mid-run (12-15); not a valid benchmark result"
        r["truth_text"] = {g: STATE_TEXT.get(v, v) for g, v in r.get("truth", {}).items()}
        self.run, self.events = r, []
        try:
            for line in (d / "events.jsonl").read_text().splitlines():
                m = json.loads(line)
                if m.get("t") == "agent_event" and (m.get("id") == tid or m.get("chat") == tid):
                    self.events.append({"rel_s": m.get("rel_s"), "kind": m.get("kind"), "text": str(m.get("text") or "")[:1500]})
        except OSError:
            pass
        self.events.append({"rel_s": None, "kind": "note", "text": "dashboard reattached; events between the restart and now are in agent.log"})
        t0 = None
        try:  # the task's start: the first logged event's time minus its offset
            first = json.loads((d / "events.jsonl").read_text().splitlines()[0])
            t0 = float(first["ts"]) - float(first.get("rel_s") or 0)
        except (OSError, IndexError, KeyError, ValueError):
            pass
        t0 = t0 or time.time() - float(st.get("elapsed_s") or 0)
        self.phase, self.msg = "running", "reattached to a run in progress (interrupted: will not count)"
        self.stop = asyncio.Event()

        async def go():
            res = {}
            try:
                res = await self._drive(d, r, adopt_t0=t0)
            finally:
                await asyncio.to_thread(post, "/bench/end", {})
                res["cost_usd"] = cost(res.get("usage"), (r.get("setup") or {}).get("model"))
                r["result"] = res
                (d / "run.json").write_text(json.dumps(r, indent=2))
                self.phase = "scoring"
        self.task = asyncio.create_task(go())
        return True

    def score(self, body: dict):
        if self.phase != "scoring" or not self.run:
            raise web.HTTPConflict(text="nothing to score")
        r, res = self.run, self.run["result"] or {}
        if r.get("task") == "find_items":
            return self._score_items(body, r, res)
        scores = {}
        for g in r["truth"]:
            s = body.get("gates", {}).get(g, {})
            found = bool(s.get("found"))
            scores[g] = {"found": found, "open_closed": found and bool(s.get("open_closed")),
                         "lock": found and bool(s.get("lock")), "evidence": found and bool(s.get("evidence"))}
        docked = bool(body.get("docked"))
        interventions = 1 if (res.get("operator_stop") or body.get("touched")) else 0
        res.update(scores=scores, docked=docked, interventions=interventions, notes=body.get("notes") or None,
                   passed=passed(res.get("end"), res.get("timeout"), interventions, scores))
        r["result"] = res
        (RUNS / r["run"] / "run.json").write_text(json.dumps(r, indent=2))
        self.phase, self.msg, self.events, self.run = "idle", "", [], None  # scored: the board is clean for the next run

    def _score_items(self, body: dict, r: dict, res: dict) -> None:
        """find_items: pass = every item found with a photo that shows it AND its tag on the map is at that item
        (both your calls, by eye). Each item's result is kept separately for partial credit."""
        scores = {}
        for name in r["truth"]:
            it = (body.get("items") or {}).get(name, {})
            found, located = bool(it.get("found")), bool(it.get("located"))
            scores[name] = {"found": found, "located": found and located}
        docked = bool(body.get("docked"))
        interventions = 1 if (res.get("operator_stop") or body.get("touched")) else 0
        ok = bool(res.get("end") == "done" and not res.get("timeout") and not interventions and
                  all(v["found"] and v["located"] for v in scores.values()))
        res.update(scores=scores, docked=docked, interventions=interventions, notes=body.get("notes") or None,
                   passed=ok, items_found=sum(1 for v in scores.values() if v["found"] and v["located"]),
                   items_total=len(scores))
        r["result"] = res
        (RUNS / r["run"] / "run.json").write_text(json.dumps(r, indent=2))
        self.phase, self.msg, self.events, self.run = "idle", "", [], None

    def state(self) -> dict:
        r = self.run or {}
        pass
        el = round(time.time() - r["t0"], 1) if self.phase == "running" and r.get("t0") else None
        return {"phase": self.phase, "msg": self.msg, "cfg": self.cfg, "run": {k: v for k, v in r.items() if k != "t0"},
                "elapsed_s": el, "events": self.events[-200:], "hub": health()}


def start_frame_to_odom(dx: float, dy: float, pose: dict) -> tuple[float, float]:
    """A point dx forward / dy left of the start pose -> the dog's odometry frame."""
    c, s_ = math.cos(pose["yaw"]), math.sin(pose["yaw"])
    return pose["x"] + c * dx - s_ * dy, pose["y"] + s_ * dx + c * dy


def located_items(r: dict) -> dict:
    """For each placed item: the agent's nearest matching tag (run memory places) and whether it is within 1 m."""
    out = {}
    start = r.get("start_pose")
    places_file = RUNS / r["run"] / "memory" / "session" / "places.json"
    try:
        places = json.loads(places_file.read_text())
    except (OSError, ValueError):
        places = []
    for name, t in (r.get("truth") or {}).items():
        if not t.get("placed") or start is None or t.get("dx") is None:
            continue
        tx, ty = start_frame_to_odom(t["dx"], t["dy"], start)
        key = ITEM_KEYS[name]
        best = None
        for p in places:
            if key not in str(p.get("name", "")).lower():
                continue
            d = math.hypot(float(p["x"]) - tx, float(p["y"]) - ty)
            if best is None or d < best[0]:
                best = (d, p["name"])
        if best:
            out[name] = {"ok": best[0] <= 1.0, "dist_m": round(best[0], 2), "tag": best[1]}
    return out


def passed(end, timeout, interventions, scores) -> bool:
    """Pass = the agent reported (done) within the limit, nobody touched the controls, every gate fully right.
    Returning to the start is recorded (result.docked) but not part of pass."""
    return bool(end == "done" and not timeout and not interventions and scores
                and all(all(v.values()) for v in scores.values()))


def runs_list() -> list[dict]:
    out = []
    for p in sorted(RUNS.glob("[0-9]*/run.json"), reverse=True)[:100]:
        try:
            r = json.loads(p.read_text())
        except Exception:
            continue
        res = r.get("result") or {}
        out.append({"run": r.get("run"), "task": r.get("task"), "model": r.get("setup", {}).get("model"), "effort": r.get("setup", {}).get("effort"),
                    "passed": res.get("passed"), "end": res.get("end"), "elapsed_s": res.get("elapsed_s"),
                    "cost_usd": res.get("cost_usd"), "scores": res.get("scores"), "truth": r.get("truth")})
    return out


def photos(rid: str) -> dict:
    ev = sorted((RUNS / rid / "evidence").glob("*.jpg"))
    d = RUNS / rid / "memory"
    fs = sorted(d.rglob("*.jpg"), key=lambda p: p.stat().st_mtime) if d.exists() else []
    return {"evidence": [str(p.relative_to(RUNS)) for p in ev], "all": [str(p.relative_to(RUNS)) for p in fs[-60:]]}


LIVE = {"pose": None, "path": None, "goal": None, "status": None, "t": 0.0}


async def watch_hub(app) -> None:
    """A viewer connection to the hub for the dashboard map: latest dog pose, DimOS goal + path (odom frame)."""
    while True:
        try:
            async with aiohttp.ClientSession() as s:
                async with s.ws_connect(f"ws://127.0.0.1:{HUB_PORT}/ws", heartbeat=10, max_msg_size=0) as ws:
                    await ws.send_json({"t": "hello", "name": "heelbench-map", "role": "viewer", "lite": True})
                    async for msg in ws:
                        if msg.type != aiohttp.WSMsgType.TEXT:
                            continue
                        try:
                            m = json.loads(msg.data)
                        except ValueError:
                            continue
                        if m.get("t") == "state" and isinstance(m.get("pose"), dict):
                            LIVE.update(pose=m["pose"], t=time.time())
                        elif m.get("t") == "dimos":
                            LIVE.update(path=m.get("path"), goal=m.get("goal"), status=m.get("status"))
        except asyncio.CancelledError:
            raise
        except Exception:
            pass
        await asyncio.sleep(2)


def make_app() -> web.Application:
    b = Bench()
    demo = Demo()
    app = web.Application()

    async def start_watch(app):
        app["watch"] = asyncio.create_task(watch_hub(app))

        async def try_adopt():
            await asyncio.sleep(2)
            if await b.adopt():
                log.info("reattached to a running bench task")
        app["adopt"] = asyncio.create_task(try_adopt())

    async def stop_watch(app):
        app["watch"].cancel()
    app.on_startup.append(start_watch)
    app.on_cleanup.append(stop_watch)

    async def h_live(req):
        return web.json_response({**LIVE, "age_s": round(time.time() - LIVE["t"], 1) if LIVE["t"] else None})

    async def h_cloud(req):
        async with aiohttp.ClientSession() as s:
            async with s.get(f"http://127.0.0.1:{HUB_PORT}/map/cloud?max={int(req.query.get('max', 200000))}",
                             timeout=aiohttp.ClientTimeout(total=15)) as r:
                return web.Response(body=await r.read(), content_type="application/json",
                                    headers={"Cache-Control": "no-store"})

    async def h_index(req):
        return web.FileResponse(HERE / "dashboard.html", headers={"Cache-Control": "no-store"})

    async def h_state(req):
        return web.json_response(await asyncio.to_thread(b.state))

    async def h_new(req):
        b.new(await req.json())
        return web.json_response({"ok": True})

    async def h_start(req):
        await b.start(await req.json())
        return web.json_response({"ok": True})

    async def h_stop(req):
        b.stop.set()
        return web.json_response({"ok": True})

    async def h_score(req):
        b.score(await req.json())
        return web.json_response({"ok": True})

    async def h_discard(req):
        """Scoring screen: throw this run away (a setup mistake, not the agent): it moves to runs/_setup-errors."""
        if b.phase == "scoring" and b.run:
            src = RUNS / b.run["run"]
            if src.exists():
                (RUNS / "_setup-errors").mkdir(exist_ok=True)
                shutil.move(str(src), str(RUNS / "_setup-errors" / src.name))
            b.phase, b.msg, b.events, b.run = "idle", "Run discarded: it does not count.", [], None
        return web.json_response({"ok": True})

    async def h_cancel_setup(req):
        if b.phase == "setup":
            b.phase, b.run = "idle", None
        return web.json_response({"ok": True})

    async def h_runs(req):
        return web.json_response({"runs": await asyncio.to_thread(runs_list)})

    async def h_photos(req):
        return web.json_response(await asyncio.to_thread(photos, req.match_info["rid"]))

    async def h_file(req):
        p = (RUNS / req.match_info["path"]).resolve()
        if RUNS.resolve() not in p.parents or not p.is_file():
            raise web.HTTPNotFound()
        return web.FileResponse(p)

    app.router.add_get("/", h_index)
    app.router.add_get("/api/state", h_state)
    app.router.add_post("/api/new", h_new)
    app.router.add_post("/api/start", h_start)
    app.router.add_post("/api/stop", h_stop)
    app.router.add_post("/api/score", h_score)
    app.router.add_post("/api/cancel", h_cancel_setup)
    app.router.add_post("/api/discard", h_discard)
    app.router.add_get("/api/runs", h_runs)
    app.router.add_get("/api/live", h_live)
    app.router.add_get("/api/cloud", h_cloud)
    app.router.add_get("/api/photos/{rid}", h_photos)
    app.router.add_get("/files/{path:.*}", h_file)

    async def h_demo_state(req):
        return web.json_response(await asyncio.to_thread(demo.state))

    async def h_demo_start(req):
        if b.phase not in ("idle", "scoring"):
            return web.json_response({"ok": False, "error": f"a bench run is {b.phase}"})
        return web.json_response(await demo.start(await req.json()))

    async def h_demo_stop(req):
        return web.json_response(await demo.stop(await req.json()))

    async def h_demo_mark(req):
        return web.json_response(demo.mark(await req.json()))
    async def h_mics(req):
        return web.json_response({"mics": await asyncio.to_thread(mics), "default": MIC})

    async def h_mictest(req):
        if demo.dir is not None:
            return web.json_response({"ok": False, "error": "recording: stop the demo first"})
        return web.json_response(await asyncio.to_thread(mic_test, (await req.json()).get("mic") or MIC))
    app.router.add_get("/api/mics", h_mics)
    app.router.add_post("/api/mictest", h_mictest)
    app.router.add_get("/api/demo", h_demo_state)
    app.router.add_post("/api/demo/start", h_demo_start)
    app.router.add_post("/api/demo/stop", h_demo_stop)
    app.router.add_post("/api/demo/mark", h_demo_mark)
    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    RUNS.mkdir(parents=True, exist_ok=True)
    web.run_app(make_app(), host="0.0.0.0", port=PORT)
