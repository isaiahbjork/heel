"""Heelbench dashboard: run the benchmark from a web page.

    .venv-cam/bin/python -m heelbench.server        # http://<mac>:8800/

New run -> reset checklist (seeded gate states) -> Start (clears the running hub via /bench/reset, sends the task once,
no follow-ups) -> live agent log, timer, tokens, cost, dog + back yard video -> Score (photos + per-gate questions) ->
run.json in heelbench/runs/<run>/. The hub keeps running the whole time; the operator keeps the phone controls.
"""
from __future__ import annotations

import asyncio
import json
import logging
import random
import shutil
import time
from pathlib import Path

import aiohttp
from aiohttp import web

from .run import (AGENT_LOG, LIVE_LOG, PORT as HUB_PORT, ROOT, RUNS, STATE_TEXT, STATES, TASKS, cost, git_hash,
                  health, post)

log = logging.getLogger("heelbench")
HERE = Path(__file__).resolve().parent
PORT = 8800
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
        self.save_cfg()
        seed = int(body["seed"]) if str(body.get("seed") or "").strip() else random.randrange(1_000_000)
        rng = random.Random(seed)
        truth = {g: "closed_locked" for g in gates}  # the operator picks each gate's state on the setup screen
        task = "lockup"
        rid = time.strftime("%Y%m%d-%H%M%S") + f"-{task}-s{seed}"
        lim = float(self.cfg["limit_min"])
        text = TASKS[task] + f" You have {lim:g} minutes."
        self.run = {"run": rid, "task": task, "task_text": text, "seed": seed, "truth": truth,
                    "truth_text": {g: STATE_TEXT[s] for g, s in truth.items()},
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
        self.run["truth_text"] = {g: STATE_TEXT[v] for g, v in self.run["truth"].items()}
        self.run["conditions"] = {"battery_start": body.get("battery") or (health() or {}).get("battery_pct"),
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
                self.msg = ("waiting: " + ", ".join(x for x, ok in (("dog link", h.get("link")),
                                                                   ("DimOS planner", b.get("planner_connected")),
                                                                   ("agent", b.get("agent_connected"))) if not ok))
                await asyncio.sleep(1)
            if not ready:
                self.msg = "not started: " + self.msg
                self.phase = "setup"
                return
            await asyncio.sleep(3)  # let the planner's first status reach the agent
            while True:  # a latched Stop / Kill in the app would cancel the task at once
                h = await asyncio.to_thread(health) or {}
                if not (h.get("stop") or h.get("estop") or h.get("fallen")):
                    break
                self.msg = "Stop is latched in the app: clear it on the phone and the run starts"
                await asyncio.sleep(1)
            self.phase = "running"
            self.msg = ""
            res = await self._drive(d, r)
        except Exception as e:
            log.exception("run failed")
            self.msg = f"runner error: {e}"
        finally:
            await asyncio.to_thread(post, "/bench/end", {})
            sess = ROOT / "go2hub" / "memory" / "session"
            if sess.exists():
                await asyncio.to_thread(shutil.copytree, sess, d / "memory", dirs_exist_ok=True)
            evd = ROOT / "go2hub" / "memory" / "evidence" / f"bench-{r['run']}"
            if evd.exists():
                await asyncio.to_thread(shutil.copytree, evd, d / "evidence", dirs_exist_ok=True)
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
            res["cost_usd"] = cost(res.get("usage"))
            r["result"] = res
            (d / "run.json").write_text(json.dumps(r, indent=2))
            if self.phase in ("running", "starting"):
                self.phase = "scoring"

    async def _drive(self, d: Path, r: dict) -> dict:
        out = {"end": None, "answer": None, "usage": None, "calls": None, "operator_stop": False, "timeout": False}
        tid = f"bench-{r['run']}"
        limit_s = float(r["setup"]["limit_min"]) * 60
        ev = open(d / "events.jsonl", "a")
        path = open(d / "path.jsonl", "a")
        last_pose = 0.0
        t0 = time.time()
        r["t0"] = t0
        async with aiohttp.ClientSession() as s:
            async with s.ws_connect(f"ws://127.0.0.1:{HUB_PORT}/ws", heartbeat=10, max_msg_size=0) as ws:
                await ws.send_json({"t": "hello", "name": "heelbench", "role": "pilot", "lite": True, "code": pair_code()})
                await asyncio.sleep(1.0)
                await ws.send_json({"t": "agent_task", "text": r["task_text"], "id": tid, "chat": tid})
                self.events.append({"rel_s": 0, "kind": "task", "text": r["task_text"]})
                cancel = False
                while True:
                    if self.stop.is_set() and not cancel:
                        out["operator_stop"] = True
                        await ws.send_json({"t": "agent_cancel", "id": tid})
                        cancel = True
                    if time.time() - t0 > limit_s and not cancel:
                        out["timeout"] = True
                        await ws.send_json({"t": "agent_cancel", "id": tid})
                        cancel = True
                        self.events.append({"rel_s": round(time.time() - t0, 1), "kind": "limit", "text": "time limit: stopped"})
                    try:
                        msg = await ws.receive(timeout=1.0)
                    except asyncio.TimeoutError:
                        if cancel and time.time() - t0 > limit_s + 60:
                            break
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
                            self.events.append({"rel_s": round(now - t0, 1), "kind": k, "text": txt[:1500]})
                            if k in ("done", "failed", "cancelled"):
                                out.update(end=k, answer=txt, usage=m.get("usage"), calls=m.get("calls"))
                                break
                    elif now - last_pose >= 1.0 and t in ("state", "telemetry", "odom", "pose"):
                        path.write(json.dumps({"ts": now, "rel_s": round(now - t0, 2), **{k: v for k, v in m.items() if k in ("t", "pose", "x", "y", "yaw", "odom", "battery_pct", "map_pose")}}) + "\n")
                        last_pose = now
        out["elapsed_s"] = round(time.time() - t0, 1)
        return out

    def score(self, body: dict):
        if self.phase != "scoring" or not self.run:
            raise web.HTTPConflict(text="nothing to score")
        r, res = self.run, self.run["result"] or {}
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
        self.phase = "idle"

    def state(self) -> dict:
        r = self.run or {}
        el = round(time.time() - r["t0"], 1) if self.phase == "running" and r.get("t0") else None
        return {"phase": self.phase, "msg": self.msg, "cfg": self.cfg, "run": {k: v for k, v in r.items() if k != "t0"},
                "elapsed_s": el, "events": self.events[-200:], "hub": health()}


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
        out.append({"run": r.get("run"), "task": r.get("task"), "model": r.get("setup", {}).get("model"),
                    "passed": res.get("passed"), "end": res.get("end"), "elapsed_s": res.get("elapsed_s"),
                    "cost_usd": res.get("cost_usd"), "scores": res.get("scores"), "truth": r.get("truth")})
    return out


def photos(rid: str) -> dict:
    ev = sorted((RUNS / rid / "evidence").glob("*.jpg"))
    d = RUNS / rid / "memory"
    fs = sorted(d.rglob("*.jpg"), key=lambda p: p.stat().st_mtime) if d.exists() else []
    return {"evidence": [str(p.relative_to(RUNS)) for p in ev], "all": [str(p.relative_to(RUNS)) for p in fs[-60:]]}


def make_app() -> web.Application:
    b = Bench()
    app = web.Application()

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
    app.router.add_get("/api/runs", h_runs)
    app.router.add_get("/api/photos/{rid}", h_photos)
    app.router.add_get("/files/{path:.*}", h_file)
    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    RUNS.mkdir(parents=True, exist_ok=True)
    web.run_app(make_app(), host="0.0.0.0", port=PORT)
