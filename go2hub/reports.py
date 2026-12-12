"""Dog trip reports: a persistent bundle per finished agent task (Watch-triggered or Ask).

On every agent task end (done / failed / cancelled) the hub writes `go2hub/reports/<task id>/` (env GO2HUB_REPORTS):
- `report.json`: summary (title, rule, camera, status, result, trip stats, timeline, images)
- `0.jpg`: the trigger snapshot (Watch tasks), `1.jpg`..`6.jpg`: the dog's photos (found frame first, then the last
  live frames of the task). JPEGs are copied out of the session memory store (wiped on hub start) or, when gone
  there, out of the chat's stored image blocks.
- `report.html` (built on demand) and `report.pdf` (headless Chrome, cached).

HTTP (pilot paired, X-Pair-Code like /watch): GET /reports (newest first), GET /reports/<id>, GET /reports/<id>.pdf,
GET /reports/<id>/report.html, GET /reports/<id>/<n>.jpg.
"""
from __future__ import annotations

import asyncio
import base64
import html
import json
import logging
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

log = logging.getLogger("go2hub.reports")

ROOT = Path(os.environ.get("GO2HUB_REPORTS", Path(__file__).with_name("reports")))
CHROME = os.environ.get("GO2HUB_CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
MAX_DOG = 6
SAVE_WAIT_S = 2.5  # the agent saves the chat file right after its done event
_ID = re.compile(r"^[A-Za-z0-9_.-]{1,96}$")
_FRAME_TXT = re.compile(r"^(?:h\d+:\s*)?frame (-?\d+):")


def safe(rid) -> str | None:
    r = str(rid or "")
    return r if _ID.match(r) and not r.startswith(".") else None


def _chats_root() -> Path:
    from .memory import MEM_DIR
    return Path(os.environ.get("GO2AGENT_CHATS") or Path(MEM_DIR) / "chats")


def _read(p: Path, default):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return default


def chat_images(messages: list) -> dict[int, str]:
    """frame id -> base64 JPEG from the chat history ("frame N: ..." text right before an image block)."""
    out: dict[int, str] = {}
    pending = None

    def walk(blocks):
        nonlocal pending
        if not isinstance(blocks, list):
            return
        for b in blocks:
            if not isinstance(b, dict):
                continue
            ty = b.get("type")
            if ty == "text":
                m = _FRAME_TXT.match(b.get("text") or "")
                pending = int(m.group(1)) if m else pending
            elif ty == "image" and pending is not None:
                data = (b.get("source") or {}).get("data")
                if data:
                    out[pending] = data
                pending = None
            elif ty == "tool_result":
                walk(b.get("content"))
    for msg in messages or []:
        walk(msg.get("content") if isinstance(msg, dict) else None)
    return out


def _first_sentence(s: str, n: int = 90) -> str:
    s = " ".join((s or "").split())
    for sep in (": ", ". ", "; "):
        i = s.find(sep)
        if 0 < i < n:
            s = s[:i]
            break
    s = re.sub(r"^(Yes|No|OK|Okay),\s+", "", s)
    s = s[:1].upper() + s[1:]
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"


def _clock(ts) -> str:
    return time.strftime("%-I:%M:%S %p", time.localtime(ts)) if ts else ""


def build(task_id: str, chat: str, end: dict, mem_dir: Path | None, ext_jpg=None) -> dict | None:
    """Write the bundle for one finished task (worker thread). ext_jpg(camera, event) -> bytes | None."""
    rid = safe(task_id)
    if rid is None:
        return None
    root = _chats_root()
    ev = [e for e in _read(root / f"{chat}.events.json", []) if isinstance(e, dict) and e.get("id") == task_id]
    cj = _read(root / f"{chat}.json", {})
    reg = {int(k): v for k, v in (cj.get("frames") or {}).items() if str(k).lstrip("-").isdigit()}
    user = next((e for e in ev if e.get("kind") == "user"), {})
    final = next((e for e in reversed(ev) if e.get("kind") in ("done", "failed", "cancelled")), None) or end
    status = final.get("kind") or end.get("kind") or "done"
    req_text = user.get("text") or ""
    rule = (re.search(r"Watch rule '(.+?)':", req_text) or [None, None])[1]
    cam_name = (re.search(r"camera '([^']+)'", req_text) or [None, None])[1]
    is_watch = task_id.startswith("w-") or chat.startswith("watch-") or req_text.startswith("Watch ")
    found = final.get("found") if isinstance(final.get("found"), dict) else None
    result = final.get("text") or ""
    t0 = user.get("ts") or (ev[0].get("ts") if ev else None) or time.time()
    t1 = final.get("ts") or time.time()

    # images -------------------------------------------------------------------------------------------
    out = ROOT / rid
    tmp = ROOT / f".{rid}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    emb = None

    def jpeg(fid) -> bytes | None:
        nonlocal emb
        if mem_dir is not None and isinstance(fid, int):
            p = mem_dir / f"{fid}.jpg"
            if p.exists():
                return p.read_bytes()
        if emb is None:
            emb = chat_images(cj.get("messages") or [])
        b = emb.get(fid)
        return base64.b64decode(b) if b else None

    images = []
    mine = {k: v for k, v in reg.items() if v.get("task") == task_id}
    trig = next((k for k, v in sorted(mine.items()) if v.get("kind") == "extcam" and v.get("src") == "watch_event"), None)
    tj = jpeg(trig) if trig is not None else None
    if tj is None and is_watch:
        snap = re.search(r"/cameras/([^/\s]+)/events/([^/\s]+)\.jpg", req_text)
        if snap and ext_jpg is not None:
            tj = ext_jpg(snap.group(1), snap.group(2))
    if tj:
        (tmp / "0.jpg").write_bytes(tj)
        tv = mine.get(trig) or {}
        images.append({"n": 0, "role": "trigger", "frame": trig, "taken": tv.get("t"),
                       "caption": f"Camera '{cam_name or tv.get('name') or 'Watch'}' at {_clock(tv.get('t') or t0)}"})
    ffid = (found or {}).get("frame") or final.get("frame")
    dog = [k for k, v in sorted(mine.items(), key=lambda kv: (kv[1].get("t") or 0, kv[0]))
           if v.get("kind") in ("camera", "zoom") and v.get("live", True)]
    pick = ([ffid] if isinstance(ffid, int) else []) + [k for k in reversed(dog) if k != ffid]
    n = 1
    for fid in pick:
        if n > MAX_DOG:
            break
        b = jpeg(fid)
        if not b:
            continue
        (tmp / f"{n}.jpg").write_bytes(b)
        v = reg.get(fid) or {}
        pose = v.get("pose") or {}
        cap = ("Found: " if fid == ffid else "") + f"frame {fid} at {_clock(v.get('t') or (found or {}).get('taken'))}"
        if pose.get("x") is not None:
            cap += f" · from ({pose['x']:.1f}, {pose['y']:.1f})"
        images.append({"n": n, "role": "found" if fid == ffid else "dog", "frame": fid, "taken": v.get("t"),
                       "caption": cap})
        n += 1

    # timeline -----------------------------------------------------------------------------------------
    tl = []
    for e in ev:
        k = e.get("kind")
        if k == "user":
            tl.append({"ts": e.get("ts"), "kind": "start", "text": "Rule fired, dog dispatched" if is_watch else
                       "Task received: " + _first_sentence(e.get("text") or "", 120)})
        elif k in ("say", "goal", "found", "done", "failed", "cancelled") and e.get("text"):
            txt = " ".join(e["text"].split())[:300]
            if k == "goal":
                g = re.match(r"goal (\d+): (.*)", txt)
                txt = f"Leg {g.group(1)}: heading to {g.group(2)}" if g else txt
            if k == "done" and tl and tl[-1]["text"] == txt:
                txt = "Report sent"
            tl.append({"ts": e.get("ts"), "kind": k, "text": txt})
    legs = sum(1 for e in ev if e.get("kind") == "goal")
    dur = max(0.0, t1 - t0)
    title = _first_sentence(result) if status == "done" and result else \
        {"failed": "Trip failed", "cancelled": "Trip stopped"}.get(status, "Dog report")
    if is_watch and rule and status == "done" and not result:
        title = rule
    rep = {
        "id": rid, "task_id": task_id, "chat": chat, "kind": "watch" if is_watch else "ask", "title": title,
        "kicker": (f"Watch report · {cam_name}" if cam_name else "Watch report") if is_watch else "Dog report",
        "rule": rule, "camera": cam_name, "request": None if is_watch else req_text, "status": status,
        "status_text": {"done": "Found and photographed" if found else "Checked and reported",
                        "failed": "Trip failed", "cancelled": "Trip stopped"}.get(status, status),
        "result": result, "found": found, "started": t0, "ended": t1, "duration_s": round(dur, 1),
        "legs": legs, "calls": final.get("calls"), "usage": final.get("usage"),
        "images": [dict(i, url=f"/reports/{rid}/{i['n']}.jpg") for i in images],
        "thumb": next((f"/reports/{rid}/{i['n']}.jpg" for i in images if i["role"] == "found"),
                      f"/reports/{rid}/{images[0]['n']}.jpg" if images else None),
        "timeline": tl, "pdf": f"/reports/{rid}.pdf",
    }
    (tmp / "report.json").write_text(json.dumps(rep, indent=1))
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    log.info("report %s: %s, %d images", rid, status, len(images))
    return rep


def render_html(rep: dict) -> str:
    e = html.escape
    imgs = rep.get("images") or []
    trig = next((i for i in imgs if i["role"] == "trigger"), None)
    dog = [i for i in imgs if i["role"] != "trigger"]
    stats = f"{rep.get('duration_s', 0):.0f} s · {rep.get('legs', 0)} legs"
    if rep.get("calls") is not None:
        stats += f" · {rep['calls']} agent steps"
    f = rep.get("found") or {}
    found = ""
    if f.get("x") is not None:
        found = f"<div class=k style='margin-top:8px'>Found at</div><div class=v>({f['x']:.1f}, {f['y']:.1f})"
        if f.get("dist_m") is not None:
            found += f" · {f['dist_m']:.1f} m from the dog"
        found += "</div>"
    when = time.strftime("%A %B %-d, %Y · %-I:%M %p", time.localtime(rep.get("started") or time.time()))
    ok = rep.get("status") == "done"
    what = (f"<div class=k>Rule</div><div class=v>{e(rep['rule'])}</div>" if rep.get("rule") else
            f"<div class=k>Request</div><div class=v>{e((rep.get('request') or '')[:400])}</div>")
    parts = [f"""<div class=card><div class=kicker>{e(rep.get('kicker') or 'Dog report')}</div>
<h1>{e(rep.get('title') or '')}</h1><div class="pill{'' if ok else ' bad'}"><i></i>{e(rep.get('status_text') or '')} · {e(when)}</div></div>
<div class=row><div class=card>{what}</div>
<div class=card style="flex:.55"><div class=k>Trip</div><div class=v>{e(stats)}</div>{found}</div></div>"""]
    if trig:
        parts.append(f"<div class=card><div class=k style='margin-bottom:8px'>What the camera saw (the trigger)</div>"
                     f"<img src='{trig['n']}.jpg'><div class=cap>{e(trig['caption'])}</div></div>")
    if rep.get("result"):
        parts.append(f"<div class=card><div class=k style='margin-bottom:6px'>Result</div>"
                     f"<div class=result>{e(rep['result'])}</div></div>")
    if dog:
        cells = "".join(f"<figure><img src='{i['n']}.jpg'><figcaption class=cap>{e(i['caption'])}</figcaption></figure>"
                        for i in dog)
        parts.append(f"<div class=card><div class=k style='margin-bottom:8px'>What the dog saw</div>"
                     f"<div class=grid>{cells}</div></div>")
    if rep.get("timeline"):
        lis = "".join(f"<li><span class=t>{e(_clock(s.get('ts')))}</span><span>{e(s.get('text') or '')}</span></li>"
                      for s in rep["timeline"])
        parts.append(f"<div class=card><div class=k style='margin-bottom:6px'>Steps</div><ol>{lis}</ol></div>")
    parts.append(f"<div class=foot>Go2 hub · task {e(rep.get('task_id') or '')}</div>")
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>{e(rep.get('title') or 'Dog report')}</title><style>
@page {{ size: Letter; margin: 0; }}
:root {{ --bg:#0f1012; --panel:rgba(255,255,255,.06); --line:rgba(255,255,255,.10); --tx:#f3f2ef; --tx2:#a9a7a2; --ok:#5fd38a; --bad:#f0a35e; }}
* {{ box-sizing:border-box; }} html {{ background:#0f1012; }}
body {{ margin:0; min-height:100vh; background:radial-gradient(1200px 700px at 20% -10%,#22303a 0%,#0f1012 55%) no-repeat #0f1012; color:var(--tx);
font:14px/1.5 -apple-system,"SF Pro Text",Inter,Helvetica,Arial,sans-serif; -webkit-print-color-adjust:exact; print-color-adjust:exact; }}
.wrap {{ padding:40px 44px; max-width:860px; margin:0 auto; }}
.card {{ background:var(--panel); border:1px solid var(--line); border-radius:18px; padding:20px 22px; margin-bottom:16px;
box-shadow:0 1px 0 rgba(255,255,255,.06) inset; break-inside:avoid; }}
.kicker {{ color:var(--tx2); font-size:12px; letter-spacing:.08em; text-transform:uppercase; }} h1 {{ font-size:26px; margin:6px 0 4px; font-weight:650; }}
.row {{ display:flex; gap:16px; }} .row>.card {{ flex:1; }} .k {{ color:var(--tx2); font-size:12px; }} .v {{ font-size:16px; font-weight:600; margin-top:2px; }}
.pill {{ display:inline-flex; align-items:center; gap:6px; font-size:12px; color:var(--ok); }} .pill i {{ width:7px; height:7px; border-radius:9px; background:currentColor; display:inline-block; }}
.pill.bad {{ color:var(--bad); }}
img {{ width:100%; border-radius:12px; display:block; }} .cap {{ color:var(--tx2); font-size:12px; margin-top:8px; }}
.grid {{ display:grid; grid-template-columns:1fr 1fr; gap:12px; }} figure {{ margin:0; break-inside:avoid; }}
ol {{ list-style:none; padding:0; margin:0; }} li {{ display:flex; gap:14px; padding:7px 0; border-top:1px solid var(--line); }} li:first-child {{ border-top:0; }}
.t {{ color:var(--tx2); min-width:92px; font-variant-numeric:tabular-nums; }} .result {{ font-size:16px; line-height:1.55; }}
.foot {{ color:var(--tx2); font-size:11px; margin-top:8px; }}
@media (max-width:600px) {{ .wrap {{ padding:16px; }} .row {{ flex-direction:column; gap:0; }} .grid {{ grid-template-columns:1fr; }} }}
</style></head><body><div class=wrap>
{''.join(parts)}
</div></body></html>"""


def make_pdf(rid: str) -> Path | None:
    """report.html -> report.pdf with headless Chrome (worker thread). Cached until report.json changes."""
    d = ROOT / rid
    rep = _read(d / "report.json", None)
    if rep is None:
        return None
    pdf = d / "report.pdf"
    if pdf.exists() and pdf.stat().st_mtime >= (d / "report.json").stat().st_mtime:
        return pdf
    page = d / "report.html"
    page.write_text(render_html(rep))
    if not Path(CHROME).exists():
        log.warning("no Chrome at %s: no PDF", CHROME)
        return None
    prof = ROOT / ".chrome-profile"
    part = d / "report.pdf.part"
    cmd = [CHROME, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
           f"--user-data-dir={prof}", "--no-pdf-header-footer", "--virtual-time-budget=5000",
           "--allow-file-access-from-files", f"--print-to-pdf={part}", page.as_uri()]
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60, check=False)
    except subprocess.TimeoutExpired:
        log.warning("report %s: Chrome timed out", rid)
        return None
    if not part.exists() or part.stat().st_size < 500:
        log.warning("report %s: Chrome made no PDF", rid)
        return None
    part.replace(pdf)
    return pdf


def list_reports() -> list[dict]:
    rows = []
    if not ROOT.exists():
        return rows
    for d in ROOT.iterdir():
        if d.name.startswith(".") or not d.is_dir():
            continue
        r = _read(d / "report.json", None)
        if not r:
            continue
        one = " ".join((r.get("result") or r.get("status_text") or "").split())
        rows.append({k: r.get(k) for k in ("id", "kind", "title", "kicker", "rule", "camera", "status", "status_text",
                                           "started", "ended", "thumb", "duration_s")}
                    | {"line": one[:160]})
    rows.sort(key=lambda r: r.get("started") or 0, reverse=True)
    return rows


class Reports:
    def __init__(self, hub):
        self.hub = hub
        self._locks: dict[str, asyncio.Lock] = {}
        self._seen: set[str] = set()
        ROOT.mkdir(parents=True, exist_ok=True)

    def on_agent_event(self, m: dict) -> None:
        """Hub event loop: called for every agent_event; builds a report a moment after a task ends."""
        if m.get("kind") not in ("done", "failed", "cancelled"):
            return
        tid, chat = str(m.get("id") or ""), str(m.get("chat") or "")
        if not safe(tid) or not safe(chat) or (tid, chat) in self._seen:
            return
        self._seen.add((tid, chat))
        hub = self.hub

        async def go():
            await asyncio.sleep(SAVE_WAIT_S)
            mem = getattr(hub, "memory", None)
            store = getattr(mem, "store", None)
            mdir = getattr(store, "frames_dir", None) if store is not None else None
            cache = {}
            cams = getattr(hub, "cameras", None)
            if cams is not None:  # event snapshots the hub already fetched (event loop side; read-only copy)
                for c in getattr(cams, "cams", {}).values():
                    for eid, b in list(getattr(c, "event_jpgs", {}).items()):
                        cache[(c.id, eid)] = b
            try:
                rep = await asyncio.to_thread(build, tid, chat, dict(m), mdir, lambda c, e: cache.get((c, e)))
                if rep:
                    hub._broadcast({"t": "report_ready", "id": rep["id"], "task_id": tid, "kind": rep["kind"],
                                    "title": rep["title"], "status": rep["status"]})
            except Exception:
                log.warning("report for %s failed", tid, exc_info=True)
        task = asyncio.get_running_loop().create_task(go())
        hub._bg_tasks.add(task)
        task.add_done_callback(hub._bg_tasks.discard)

    # HTTP --------------------------------------------------------------------------------------------
    def _ok(self, req) -> bool:
        cams = getattr(self.hub, "cameras", None)
        return cams._pilot_ok(req) if cams is not None else True

    def routes(self) -> list:
        from aiohttp import web

        def deny():
            return web.json_response({"error": "pairing code required (X-Pair-Code)"}, status=403)

        def rid_of(req) -> str:
            rid = safe(req.match_info["rid"])
            if rid is None or not (ROOT / rid / "report.json").exists():
                raise web.HTTPNotFound(text="no such report")
            return rid

        async def h_list(req):
            if not self._ok(req):
                return deny()
            return web.json_response({"reports": await asyncio.to_thread(list_reports)},
                                     headers={"Cache-Control": "no-store"})

        async def h_one(req):
            if not self._ok(req):
                return deny()
            rid = rid_of(req)
            return web.json_response(_read(ROOT / rid / "report.json", {}), headers={"Cache-Control": "no-store"})

        async def h_pdf(req):
            if not self._ok(req):
                return deny()
            rid = rid_of(req)
            lock = self._locks.setdefault(rid, asyncio.Lock())
            async with lock:
                pdf = await asyncio.to_thread(make_pdf, rid)
            if pdf is None:
                return web.json_response({"error": "PDF renderer not available"}, status=503)
            return web.FileResponse(pdf, headers={"Content-Type": "application/pdf",
                                                  "Content-Disposition": f'inline; filename="dog-report-{rid}.pdf"'})

        async def h_html(req):
            if not self._ok(req):
                return deny()
            rid = rid_of(req)
            rep = _read(ROOT / rid / "report.json", {})
            return web.Response(text=render_html(rep), content_type="text/html")

        async def h_jpg(req):
            if not self._ok(req):
                return deny()
            rid = rid_of(req)
            n = req.match_info["n"]
            p = ROOT / rid / f"{int(n)}.jpg"
            if not p.exists():
                raise web.HTTPNotFound()
            return web.FileResponse(p, headers={"Content-Type": "image/jpeg", "Cache-Control": "max-age=86400"})

        return [web.get("/reports", h_list),
                web.get(r"/reports/{rid:[A-Za-z0-9_.-]+}.pdf", h_pdf),
                web.get(r"/reports/{rid:[A-Za-z0-9_.-]+}/report.html", h_html),
                web.get(r"/reports/{rid:[A-Za-z0-9_.-]+}/{n:\d+}.jpg", h_jpg),
                web.get(r"/reports/{rid:[A-Za-z0-9_.-]+}", h_one)]
