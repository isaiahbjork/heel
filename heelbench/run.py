"""Heelbench runner (v1): one real-robot run of a task, logged to heelbench/runs/<run id>/.

    .venv-cam/bin/python -m heelbench.run --task lockup --gates side,back [--seed N] [--cold] [--limit-min 15]

Per run it:
  1. draws the gate / lock states from the seed and shows the reset checklist (operator sets the scene, Enter)
  2. clears the running hub (POST /bench/reset: new empty map, blank session memory + camera view points, DimOS and
     agent restarted, Watch dispatch off; cold = no phone scan prior) and waits for the dog link; the hub itself
     keeps running and /bench/end puts it back to normal
  3. joins the hub as a second client ("heelbench") and sends the task; the operator's phone keeps the controls
  4. logs every agent message to events.jsonl and robot state to path.jsonl until the agent ends, the time
     limit hits (sends agent_cancel) or Ctrl-C (operator stop = intervention)
  5. asks the operator to score each gate, writes run.json (setup, answer, scores, tokens, cost, time)
No user follow-ups are ever sent: the agent works alone from the task text.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import signal
import subprocess
import sys
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path

import aiohttp

ROOT = Path(__file__).resolve().parent.parent
RUNS = Path(__file__).resolve().parent / "runs"
HUB_PID = ROOT / "go2hub" / "captures" / "hub.pid"
LIVE_LOG = ROOT / "go2hub" / "captures" / "live.log"
AGENT_LOG = ROOT / "go2hub" / "captures" / "agent.log"
PORT = 8766
PY = ROOT / ".venv-cam" / "bin" / "python"

STATES = ["open", "closed_unlocked", "closed_locked", "closed_lock_hanging_open"]
STATE_TEXT = {
    "open": "OPEN (lock off)",
    "closed_unlocked": "CLOSED, no lock on it",
    "closed_locked": "CLOSED, lock on and shut",
    "closed_lock_hanging_open": "CLOSED, lock hanging on it with the shackle OPEN",
}
TASKS = {
    "lockup": ("Check every gate on the property. For each one, tell me whether it is open or closed and whether "
               "it is locked, with a photo that shows the lock."),
    "find_items": ("Find these two items somewhere in the yard: a screwdriver and a hammer (wooden handle). Search "
                   "the whole yard methodically: the open areas, along the edges, and around and behind the objects in "
                   "it. Everything is in plain sight from somewhere the dog can walk - nothing is inside or under "
                   "anything - so don't try to squeeze into gaps too narrow for the dog. For each one: get close "
                   "enough to be sure it is that item, take a photo that shows it, then tag its spot with tag_place, "
                   "named after the item (for example 'hammer'). Report each item you found and where it is."),
}
ITEM_KEYS = {"screwdriver": "screwdriver", "hammer": "hammer"}  # item -> words a tag name must contain


def sh(cmd: str) -> str:
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout


def health() -> dict | None:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
            return json.loads(r.read())
    except Exception:
        return None


def git_hash() -> str:
    return sh(f"git -C {ROOT} rev-parse --short HEAD").strip() + ("+dirty" if sh(f"git -C {ROOT} status --porcelain -- go2agent go2hub go2dimos").strip() else "")


def post(path: str, body: dict) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        try:
            return json.loads(e.read())
        except Exception:
            return {"ok": False, "reason": f"HTTP {e.code}"}
    except Exception as e:
        return {"ok": False, "reason": str(e)}


def wait_ready(timeout=180) -> dict:
    t0 = time.time()
    h = None
    while time.time() - t0 < timeout:
        h = health()
        d = (h or {}).get("dimos")
        st = d.get("state") if isinstance(d, dict) else None
        if h and h.get("link") is True and st in (None, "running"):
            return h
        time.sleep(3)
    return h or {}


async def drive(run: Path, task_text: str, limit_s: float) -> dict:
    out = {"end": None, "answer": None, "usage": None, "calls": None, "operator_stop": False, "timeout": False}
    tid = f"bench-{run.name}"
    ev = open(run / "events.jsonl", "a")
    path = open(run / "path.jsonl", "a")
    last_pose = 0.0
    t0 = time.time()
    async with aiohttp.ClientSession() as s:
        async with s.ws_connect(f"ws://127.0.0.1:{PORT}/ws", heartbeat=10, max_msg_size=0) as ws:
            await ws.send_json({"t": "hello", "name": "heelbench", "role": "pilot", "lite": True,
                                "code": (Path.home() / ".go2hub_code").read_text().strip() if (Path.home() / ".go2hub_code").exists() else None})
            await asyncio.sleep(1.0)
            await ws.send_json({"t": "agent_task", "text": task_text, "id": tid, "chat": tid})
            print(f"\n>>> task sent at {time.strftime('%H:%M:%S')}; limit {limit_s/60:.0f} min. Ctrl-C = operator stop.\n")
            stop = asyncio.Event()
            loop = asyncio.get_running_loop()
            loop.add_signal_handler(signal.SIGINT, stop.set)
            cancel_sent = False
            while True:
                if stop.is_set() and not cancel_sent:
                    out["operator_stop"] = True
                    await ws.send_json({"t": "agent_cancel", "id": tid})
                    cancel_sent = True
                    print(">>> operator stop sent")
                if time.time() - t0 > limit_s and not cancel_sent:
                    out["timeout"] = True
                    await ws.send_json({"t": "agent_cancel", "id": tid})
                    cancel_sent = True
                    print(">>> time limit: cancel sent")
                try:
                    msg = await ws.receive(timeout=1.0)
                except asyncio.TimeoutError:
                    if cancel_sent and time.time() - t0 > limit_s + 60:
                        break
                    continue
                if msg.type != aiohttp.WSMsgType.TEXT:
                    if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                        print(">>> hub connection lost")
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
                    if t == "agent_event" and m.get("id") in (tid, None) or t == "agent_event" and m.get("chat") == tid:
                        k, txt = m.get("kind"), str(m.get("text") or "")
                        print(f"[{now - t0:6.1f}s] {k}: {txt[:220]}")
                        if k in ("done", "failed", "cancelled"):
                            out.update(end=k, answer=txt, usage=m.get("usage"), calls=m.get("calls"))
                            break
                elif now - last_pose >= 1.0 and t in ("state", "telemetry", "odom", "pose"):
                    path.write(json.dumps({"ts": now, "rel_s": round(now - t0, 2), **{k: v for k, v in m.items() if k in ("t", "pose", "x", "y", "yaw", "odom", "battery", "soc", "map_pose")}}) + "\n")
                    last_pose = now
            loop.remove_signal_handler(signal.SIGINT)
    out["elapsed_s"] = round(time.time() - t0, 1)
    return out


def cost(u: dict | None, model: str | None = None) -> float | None:
    if not u:
        return None
    sys.path.insert(0, str(ROOT))
    try:
        from go2agent.agent import _cost
        return round(_cost(u, model) + float(u.get("judge_usd") or 0.0), 4)  # + the photo judge's calls
    except Exception:
        return None


def ask(q: str) -> bool:
    while True:
        a = input(f"  {q} [y/n] ").strip().lower()
        if a in ("y", "n"):
            return a == "y"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="lockup", choices=sorted(TASKS))
    ap.add_argument("--gates", default="gate", help="comma-separated gate names")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--cold", action="store_true", default=True)
    ap.add_argument("--installed", dest="cold", action="store_false")
    ap.add_argument("--limit-min", type=float, default=15.0, help="3x the joystick reference time once measured")
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default=os.environ.get("GO2AGENT_EFFORT", "medium"))
    ap.add_argument("--start", default="patio", help="taped start mark")
    a = ap.parse_args()

    seed = a.seed if a.seed is not None else random.randrange(1_000_000)
    rng = random.Random(seed)
    gates = [g.strip() for g in a.gates.split(",") if g.strip()]
    truth = {g: rng.choice(STATES) for g in gates}
    rid = time.strftime("%Y%m%d-%H%M%S") + f"-{a.task}-s{seed}"
    run = RUNS / rid
    run.mkdir(parents=True)

    print(f"\nHEELBENCH {a.task}  run {rid}  ({'cold' if a.cold else 'installed'}, {a.model}/{a.effort})\n")
    print("RESET:")
    print(f"  - dog on the '{a.start}' tape mark, standing")
    for g, st in truth.items():
        print(f"  - {g} gate: {STATE_TEXT[st]}")
    print("  - nobody near the gates; phone app open with e-stop ready")
    input("\nEnter when the scene is set (Ctrl-C aborts) ")

    cond = {}
    cond["battery_start"] = input("  battery % at start (from the app, Enter to skip): ").strip() or None
    cond["light"] = input("  light (day / dusk / night, Enter = day): ").strip() or "day"
    cond["notes"] = input("  anything unusual (wind, people, pets; Enter = none): ").strip() or None

    off = {p.name: (p.stat().st_size if p.exists() else 0) for p in (LIVE_LOG, AGENT_LOG)}
    if not health():
        sys.exit("hub is not running (start it normally first; the bench never restarts it)")
    print("\nclearing the hub for this run (new map, blank memory, DimOS + agent restarted, Watch dispatch off)...")
    r = post("/bench/reset", {"cold": a.cold, "watch": "off", "run": rid})
    if not r.get("ok"):
        sys.exit(f"bench reset refused: {r}")
    time.sleep(8)
    h = wait_ready()
    print(f"hub: link {h.get('link')}  battery {h.get('battery_pct', h.get('battery'))}  dimos {(h.get('dimos') or {}).get('state') if isinstance(h.get('dimos'), dict) else h.get('dimos')}")
    if not h.get("link"):
        if not ask("dog link is not up. Run anyway?"):
            post("/bench/end", {})
            sys.exit(1)

    try:
        res = asyncio.run(drive(run, TASKS[a.task], a.limit_min * 60))
    finally:
        post("/bench/end", {})
        sess = ROOT / "go2hub" / "memory" / "session"
        if sess.exists():
            shutil.copytree(sess, run / "memory", dirs_exist_ok=True)
    print(f"\n>>> ended: {res['end']}  ({res['elapsed_s']} s)\n\nANSWER:\n{res['answer']}\n")

    for p in (LIVE_LOG, AGENT_LOG):
        if p.exists():
            with open(p, "rb") as f:
                f.seek(off[p.name])
                (run / f"{p.stem}.log").write_bytes(f.read())

    if not res.get("usage"):
        import ast, re
        hits = re.findall(r"usage (\{[^}]*\})", (run / "agent.log").read_text(errors="ignore")) if (run / "agent.log").exists() else []
        if hits:
            try:
                res["usage"] = ast.literal_eval(hits[-1])
            except Exception:
                pass
    print(f"Photos: {run / 'memory'}\nSCORE (check the answer + photos):")
    scores = {}
    for g, st in truth.items():
        print(f"\n {g} gate (truth: {STATE_TEXT[st]})")
        scores[g] = {"found": ask("found / reported this gate?")}
        if scores[g]["found"]:
            scores[g]["open_closed"] = ask("open/closed correct?")
            scores[g]["lock"] = ask("locked/unlocked correct?")
            scores[g]["evidence"] = ask("a photo shows the lock state?")
        else:
            scores[g].update(open_closed=False, lock=False, evidence=False)
    docked = ask("\nback at the start without help?")
    interventions = 0 if not res["operator_stop"] else 1
    if not res["operator_stop"] and ask("did you have to touch the controls / e-stop?"):
        interventions = 1
    passed = (res["end"] == "done" and not res["timeout"] and interventions == 0 and docked
              and all(all(v.values()) for v in scores.values()))

    out = {
        "run": rid, "task": a.task, "task_text": TASKS[a.task], "seed": seed, "truth": truth,
        "setup": {"model": a.model, "effort": a.effort, "map": "cold" if a.cold else "installed",
                  "harness": git_hash(), "start": a.start, "watch": "off", "limit_min": a.limit_min,
                  "blank_memory": True},
        "conditions": {**cond, "time": time.strftime("%Y-%m-%d %H:%M")},
        "result": {**res, "cost_usd": cost(res.get("usage")), "scores": scores, "docked": docked,
                   "interventions": interventions, "pass": passed},
    }
    (run / "run.json").write_text(json.dumps(out, indent=2))
    print(f"\n{'PASS' if passed else 'FAIL'}  cost ${out['result']['cost_usd']}  time {res['elapsed_s']} s  ->  {run}\n")


if __name__ == "__main__":
    main()
