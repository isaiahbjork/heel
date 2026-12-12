#!/usr/bin/env python3
"""Mock go2hub for the Go2Stick app. Speaks the contract in docs/PROTOCOL.md.

No dog, no WebRTC: fake MJPEG (a generated test card with a frame counter),
synthetic LiDAR (a room with a ring of pillars), a robot that walks in a
circle, and state at 10 Hz. Every control message a client sends is logged
(stdout and ios/mock_hub.log) so app tests can check what was sent.

It mimics the hub's safety rules closely enough to test the app: one
controller, pilot can take control, 300 ms move lease, e-stop latched until the
controller clears it.

Run (venv is disposable; rebuild with the line below):
  uv venv --python 3.12 ios/.venv-mock
  uv pip install --python ios/.venv-mock/bin/python aiohttp pillow numpy
  ios/.venv-mock/bin/python ios/mock_hub.py --port 8775 [--require-code [--code 246810]] [--fake-rssi] [--no-bonjour]
Use 8775: 8765 is the real hub. Pairing, hello_ack, avoid / set_avoid, ping/pong and dog_link
follow the contract; --code is a test value, not the real hub's code.
DimOS planner contract (goal / cancel_goal / dimos / state.dimos) is faked in-process, always dry run:
goal -> planning 0.4 s -> driving (straight path from the pose) -> arrived after 8 s; > 25 m away -> failed
"no path". --no-dimos turns it off (state.dimos null, goals dropped).
Stop vs kill and fall (contract "Stop vs kill, and fall auto-kill"): `stop` from any client latches state.stop
(moves refused, planner goal cancelled "stop"); clear_estop (controller) clears stop and e-stop. --fall-after S
fakes a fall S seconds after start (and again S seconds after each recovery): StopMove + Damp, state.fallen +
state.fall, planner goal cancelled "fall"; every move and action except `recovery` refused until the controller
sends recovery (refused while an e-stop is latched). --stance-warning TEXT sets state.stance.warning.

Bonjour: advertises _go2hub._tcp with macOS `dns-sd -R` (killed on exit).
"""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import logging
import math
import os
import struct
import subprocess
import time

import numpy as np
from aiohttp import WSMsgType, web
from PIL import Image, ImageDraw

MAGIC = b"GO2LIDR1"
HERE = os.path.dirname(os.path.abspath(__file__))
log = logging.getLogger("mock_hub")
CHILDREN: list[subprocess.Popen] = []


class Hub:
    def __init__(self, fps: float, lidar_hz: float):
        self.fps = fps
        self.lidar_hz = lidar_hz
        self.clients: dict[int, dict] = {}  # id(ws) -> {name, role, ws}
        self.controller: str | None = None
        self.controller_id: int | None = None
        self.estop = False
        self.mode = "lying"
        self.body_height = 0.0
        self.battery = 87.0
        self.cmd = (0.0, 0.0, 0.0)
        self.cmd_ts = 0.0
        self.pose = [0.0, 0.0, 0.0, 0.0]  # x y z yaw
        self.vel = [0.0, 0.0, 0.0]
        self.frames = 0
        self.fps_meas = 0.0
        self.t0 = time.time()
        self.cloud = self._make_cloud()
        self.no_rssi = True
        self.code: str | None = None  # pairing code when --require-code
        self.bad_codes: list[float] = []
        self.avoid: bool | None = False
        # fake DimOS planner (contract: "DimOS planner" in docs/PROTOCOL.md)
        self.dimos_on = True
        self.d_status, self.d_goal, self.d_path, self.d_reason = "idle", None, [], None
        self.d_t0 = 0.0
        self.d_sent = 0.0
        self.d_dirty = True
        # stop / fall / stance
        self.stop = False
        self.fallen = False
        self.fall: dict | None = None
        self.fall_after: float | None = None
        self.fall_armed_at = time.time()
        self.stance = {"roll_deg": 1.2, "pitch_deg": -0.8, "body_height": 0.0, "mode": "lying", "warning": None}

    # ---------- synthetic world ----------
    def _make_cloud(self) -> np.ndarray:
        rng = np.random.default_rng(1)
        pts = []
        # floor patch 10 x 10 m, sparse
        f = rng.uniform(-5, 5, (6000, 2))
        pts.append(np.c_[f, rng.normal(0, 0.01, 6000)])
        # four walls, 2.4 m high
        for axis, val in ((0, -5), (0, 5), (1, -5), (1, 5)):
            w = rng.uniform(-5, 5, 3000)
            z = rng.uniform(0, 2.4, 3000)
            xy = np.zeros((3000, 2))
            xy[:, axis] = val
            xy[:, 1 - axis] = w
            pts.append(np.c_[xy, z])
        # eight pillars
        for k in range(8):
            a = k * math.pi / 4
            cx, cy = 3 * math.cos(a), 3 * math.sin(a)
            th = rng.uniform(0, 2 * math.pi, 800)
            z = rng.uniform(0, 1.2 + 0.15 * k, 800)
            pts.append(np.c_[cx + 0.2 * np.cos(th), cy + 0.2 * np.sin(th), z])
        return np.vstack(pts).astype(np.float32)

    def lidar_frame(self) -> bytes:
        rng = np.random.default_rng()
        pts = self.cloud + rng.normal(0, 0.01, self.cloud.shape).astype(np.float32)
        pts = pts[:30000]
        head = MAGIC + struct.pack("<Id", len(pts), time.time())
        return head + pts.astype("<f2").tobytes()

    def state(self) -> dict:
        return {
            "t": "state",
            "pose": dict(zip("x y z yaw".split(), [round(v, 3) for v in self.pose])),
            "vel": {"vx": self.vel[0], "vy": self.vel[1], "wz": self.vel[2]},
            "mode": self.mode,
            "body_height": self.body_height,
            "battery_pct": round(self.battery),
            "link": True,
            "dog_link": {
                "rtt_ms": round(18 + 6 * math.sin(time.time() / 7), 1),
                "loss_pct": 0.0,
                "video_fps": self.fps_meas,
                # null like the real hub today; --fake-rssi swings it -50..-80 dBm over ~2 min.
                "rssi_dbm": None if self.no_rssi else round(-65 + 15 * math.sin(time.time() / 20)),
            },
            "controller": self.controller,
            "estop": self.estop,
            "avoid": self.avoid,
            "stop": self.stop,
            "fallen": self.fallen,
            "fall": self.fall,
            "stance": self.stance,
            "dimos": {"running": True, "status": self.d_status, "dry_run": True, "guard": False} if self.dimos_on else None,
            "ts": time.time(),
        }

    def dimos_msg(self) -> dict:
        return {"t": "dimos", "status": self.d_status, "goal": self.d_goal, "path": self.d_path, "dry_run": True,
                "guard": False, "reason": self.d_reason, "map_age_s": 0.0, "ts": time.time()}

    def _d_set(self, status, reason=None):
        self.d_status, self.d_reason, self.d_dirty = status, reason, True
        log.info("dimos -> %s%s", status, f" ({reason})" if reason else "")

    def dimos_tick(self) -> dict | None:
        """Advance the fake planner; returns a dimos message on change or once a second."""
        if not self.dimos_on:
            return None
        el = time.time() - self.d_t0
        if self.d_status == "planning" and el > 0.4:
            gx, gy = self.d_goal["x"], self.d_goal["y"]
            x0, y0 = self.pose[0], self.pose[1]
            d = math.hypot(gx - x0, gy - y0)
            if d > 25:
                self.d_goal = None
                self._d_set("failed", "no path")
            elif d < 0.3:
                self._d_set("arrived")
            else:
                n = max(2, min(200, int(d / 0.1) + 1))
                self.d_path = [[round(x0 + (gx - x0) * i / (n - 1), 3), round(y0 + (gy - y0) * i / (n - 1), 3)]
                               for i in range(n)]
                self._d_set("driving")
        elif self.d_status == "driving" and el > 8.4:
            self.d_path = []
            self._d_set("arrived")
        if self.d_dirty or time.time() - self.d_sent > 1.0:
            self.d_dirty, self.d_sent = False, time.time()
            return self.dimos_msg()
        return None

    def _cancel_goal(self, reason: str):
        if self.dimos_on and self.d_status in ("planning", "driving", "blocked"):
            self.d_goal, self.d_path = None, []
            self._d_set("idle", reason)

    def fall_tick(self):
        if self.fall_after is None or self.fallen or time.time() - self.fall_armed_at < self.fall_after:
            return
        self.fallen = True
        self.cmd = (0.0, 0.0, 0.0)
        self.fall = {"reason": "tilt", "roll_deg": 71.4, "pitch_deg": -12.3, "body_height": 0.09,
                     "mode": 7, "ts": time.time()}
        log.info("FALL (fake): StopMove + Damp, fallen latched %s", self.fall)
        self.mode, self.body_height = "damp", 0.0
        self._cancel_goal("fall")

    def step(self, dt: float):
        self.fall_tick()
        # move lease: 300 ms without a move message means stop
        if time.time() - self.cmd_ts > 0.3 or self.estop or self.stop or self.fallen:
            self.cmd = (0.0, 0.0, 0.0)
        vx, vy, wz = self.cmd
        yaw = self.pose[3]
        self.pose[0] += (vx * math.cos(yaw) - vy * math.sin(yaw)) * dt
        self.pose[1] += (vx * math.sin(yaw) + vy * math.cos(yaw)) * dt
        self.pose[3] = (yaw + wz * dt + math.pi) % (2 * math.pi) - math.pi
        self.pose[2] = self.body_height
        self.vel = [round(vx, 3), round(vy, 3), round(wz, 3)]
        self.battery = max(5.0, self.battery - dt * 0.002)

    # ---------- control ----------
    def handle(self, cid: int, msg: dict) -> dict | None:
        """Apply one client message. Returns a reply for that client only (hello_ack), or None."""
        c = self.clients[cid]
        t = msg.get("t")
        shown = dict(msg, code="******") if "code" in msg else msg  # never log the code
        log.info("RX %s(%s): %s", c["name"], c["role"], json.dumps(shown))
        if t == "hello":
            c["name"] = str(msg.get("name", "client"))
            want = msg.get("role", "viewer")
            code_ok = None
            role = want
            if want == "pilot" and self.code:
                now = time.time()
                self.bad_codes = [x for x in self.bad_codes if now - x < 60]
                if len(self.bad_codes) >= 5:
                    code_ok, role = False, "viewer"
                    log.info("pairing locked (5 wrong codes in 60 s)")
                elif str(msg.get("code", "")) == self.code:
                    code_ok = True
                else:
                    code_ok, role = False, "viewer"
                    self.bad_codes.append(now)
            c["role"] = role
            c["paired"] = role == "pilot" and bool(self.code)
            if self.controller_id == cid and role != "pilot" and self.code:
                self._release(cid)
            if self.controller is None and (role == "pilot" or not self.code):
                self._grant(cid)
            return {"t": "hello_ack", "role": role, "code_ok": code_ok, "code_required": bool(self.code)}
        elif t == "take_control":
            if c["role"] == "pilot" or (self.controller is None and not self.code):
                self._grant(cid)
        elif t == "estop":
            self.estop = True
            self.cmd = (0.0, 0.0, 0.0)
            self.mode = "damp"
            self.body_height = 0.0
            log.info("ESTOP latched by %s", c["name"])
            self._cancel_goal("estop")
        elif t == "stop":  # any client: StopMove only, dog stays standing, latched
            self.stop = True
            self.cmd = (0.0, 0.0, 0.0)
            if self.mode == "walking":
                self.mode = "standing"
            log.info("STOP latched by %s", c["name"])
            self._cancel_goal("stop")
        elif t == "cancel_goal":  # any client, like e-stop
            if self.dimos_on:
                self.d_goal, self.d_path = None, []
                self._d_set("idle", "cancelled")
        elif t == "goal":
            ok = cid == self.controller_id or (self.controller is None and c["role"] == "pilot")
            try:
                gx, gy = float(msg["x"]), float(msg["y"])
            except (KeyError, TypeError, ValueError):
                ok = False
            if not self.dimos_on or not ok:
                log.info("dropped goal from %s (%s)", c["name"], "no planner" if not self.dimos_on else "not allowed")
            else:
                self.d_goal, self.d_path, self.d_t0 = {"x": gx, "y": gy}, [], time.time()
                self._d_set("planning")
        elif cid != self.controller_id:
            log.info("ignored %s: %s is not the controller", t, c["name"])
        elif t == "clear_estop":  # clears stop and e-stop
            if self.estop and not self.fallen:
                self.mode = "lying"
            self.estop = False
            self.stop = False
            log.info("STOP/ESTOP cleared by %s", c["name"])
        elif t == "set_avoid":
            if not (self.code and c.get("paired")):
                log.info("ignored set_avoid: needs pairing on and a paired pilot")
            else:
                self.avoid = bool(msg.get("enable"))
                log.info("avoid -> %s", self.avoid)
        elif self.estop:
            log.info("ignored %s: e-stop latched", t)
        elif self.fallen and not (t == "action" and msg.get("name") == "recovery"):
            log.info("refused %s: fallen", t if t != "action" else f"action {msg.get('name')}")
        elif t == "move" and self.stop:
            log.info("refused move: stop latched")
        elif t == "move":
            self.cmd = (
                max(-0.5, min(0.5, float(msg.get("vx", 0)))),
                max(-0.3, min(0.3, float(msg.get("vy", 0)))),
                max(-1.0, min(1.0, float(msg.get("wz", 0)))),
            )
            self.cmd_ts = time.time()
            self.mode = "walking"
        elif t == "action":
            name = msg.get("name")
            if name == "recovery" and self.fallen:
                self.fallen, self.fall = False, None
                self.fall_armed_at = time.time()  # grace, then the next fake fall (if --fall-after)
                log.info("RECOVERY: fallen cleared by %s", c["name"])
            self.mode = {"stand": "standing", "sit": "sitting", "recovery": "standing", "balance": "balance"}.get(name, self.mode)
            self.body_height = {"standing": 0.32, "balance": 0.32, "sitting": 0.15}.get(self.mode, 0.0)
        return None

    def _release(self, cid: int):
        if self.controller_id == cid:
            self.controller_id = None
            self.controller = None
            self.cmd = (0.0, 0.0, 0.0)

    def _grant(self, cid: int):
        self.controller_id = cid
        self.controller = self.clients[cid]["name"]
        log.info("controller -> %s", self.controller)


def test_card(w: int, h: int, n: int, hub: Hub) -> bytes:
    img = Image.new("RGB", (w, h), (40, 44, 52))
    d = ImageDraw.Draw(img)
    bars = [(200, 200, 200), (200, 200, 60), (60, 200, 200), (60, 200, 60), (200, 60, 200), (200, 60, 60), (60, 60, 200)]
    bw = w // len(bars)
    for i, col in enumerate(bars):
        d.rectangle([i * bw, 0, (i + 1) * bw, int(h * 0.55)], fill=col)
    x = int((n * 8) % w)
    d.rectangle([x, int(h * 0.6), x + 40, int(h * 0.7)], fill=(255, 255, 255))
    txt = f"mock go2hub  frame {n}  {time.strftime('%H:%M:%S')}  mode {hub.mode}  estop {hub.estop}"
    d.text((24, int(h * 0.78)), txt, fill=(240, 240, 240), font_size=36)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=70)
    return buf.getvalue()


async def main_async(args):
    hub = Hub(args.fps, args.lidar_hz)
    hub.no_rssi = not args.fake_rssi
    hub.dimos_on = not args.no_dimos
    hub.fall_after = args.fall_after
    if args.stance_warning:
        hub.stance["warning"] = args.stance_warning
        hub.stance["roll_deg"] = 38.0
    if args.require_code:
        hub.code = args.code
        log.info("pairing on: code %s", hub.code)
    latest = {"jpg": test_card(1280, 720, 0, hub)}
    frame_event = asyncio.Condition()

    async def video_loop():
        n = 0
        times = []
        while True:
            n += 1
            latest["jpg"] = await asyncio.to_thread(test_card, 1280, 720, n, hub)
            times = [t for t in times if time.time() - t < 2] + [time.time()]
            hub.fps_meas = round(len(times) / 2, 1)
            async with frame_event:
                frame_event.notify_all()
            await asyncio.sleep(1 / hub.fps)

    async def sim_loop():
        last = time.time()
        while True:
            await asyncio.sleep(0.02)
            now = time.time()
            hub.step(now - last)
            last = now

    async def broadcast_loop():
        k = 0
        while True:
            await asyncio.sleep(0.1)
            k += 1
            s = json.dumps(hub.state())
            dm = hub.dimos_tick()
            dms = json.dumps(dm) if dm else None
            lid = hub.lidar_frame() if k % max(1, round(10 / hub.lidar_hz)) == 0 else None
            for c in list(hub.clients.values()):
                ws = c["ws"]
                if ws.closed:
                    continue
                try:
                    await ws.send_str(s)
                    if dms:
                        await ws.send_str(dms)
                    if lid is not None:
                        await ws.send_bytes(lid)
                except Exception as e:  # client went away mid-send
                    log.info("send failed to %s: %s", c["name"], e)

    async def health(_req):
        return web.json_response({
            "link": True, "dog_ip": "mock", "clients": len(hub.clients),
            "controller": hub.controller, "estop": hub.estop, "fps_video": hub.fps_meas,
            "code_required": bool(hub.code), "avoid": hub.avoid, "move_via": "sport",
            "stop": hub.stop, "fallen": hub.fallen,
        })

    async def snapshot(_req):
        return web.Response(body=latest["jpg"], content_type="image/jpeg")

    async def mjpeg(req):
        resp = web.StreamResponse(headers={"Content-Type": "multipart/x-mixed-replace; boundary=go2frame",
                                           "Cache-Control": "no-cache"})
        await resp.prepare(req)
        log.info("video client %s", req.remote)
        try:
            while True:
                async with frame_event:
                    await frame_event.wait()
                jpg = latest["jpg"]
                await resp.write(b"--go2frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
        except (ConnectionResetError, asyncio.CancelledError):
            log.info("video client gone %s", req.remote)
        return resp

    async def ws_handler(req):
        ws = web.WebSocketResponse(heartbeat=5)
        await ws.prepare(req)
        cid = id(ws)
        hub.clients[cid] = {"name": "anon", "role": "viewer", "ws": ws}
        log.info("ws open %s", req.remote)
        try:
            async for m in ws:
                if m.type == WSMsgType.TEXT:
                    try:
                        msg = json.loads(m.data)
                        if msg.get("t") == "ping":  # answered at once, not logged (1 Hz noise)
                            await ws.send_str(json.dumps({"t": "pong", "id": msg.get("id")}))
                            continue
                        reply = hub.handle(cid, msg)
                        if reply:
                            await ws.send_str(json.dumps(reply))
                    except (ValueError, TypeError) as e:
                        log.info("bad message %r: %s", m.data[:200], e)
        finally:
            hub.clients.pop(cid, None)
            hub._release(cid)
            log.info("ws closed %s", req.remote)
        return ws

    app = web.Application()
    app.router.add_get("/health", health)
    app.router.add_get("/snapshot.jpg", snapshot)
    app.router.add_get("/video.mjpeg", mjpeg)
    app.router.add_get("/ws", ws_handler)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, args.host, args.port).start()
    log.info("mock go2hub on %s:%d (pid %d)", args.host, args.port, os.getpid())

    dnssd = None
    if not args.no_bonjour:
        dnssd = subprocess.Popen(["dns-sd", "-R", args.name, "_go2hub._tcp", "local", str(args.port)],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        CHILDREN.append(dnssd)
        log.info("bonjour %s._go2hub._tcp (dns-sd pid %d)", args.name, dnssd.pid)
    try:
        await asyncio.gather(video_loop(), sim_loop(), broadcast_loop())
    finally:
        if dnssd:
            dnssd.terminate()
        await runner.cleanup()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=int(os.environ.get("GO2HUB_PORT", 8765)))
    ap.add_argument("--fps", type=float, default=15)
    ap.add_argument("--lidar-hz", type=float, default=5)
    ap.add_argument("--name", default="Mock go2hub")
    ap.add_argument("--no-bonjour", action="store_true")
    ap.add_argument("--fake-rssi", action="store_true", help="fill dog_link.rssi_dbm (default null, like the real hub)")
    ap.add_argument("--require-code", action="store_true", help="pairing on: pilots need --code")
    ap.add_argument("--code", default="246810", help="mock pairing code (test value)")
    ap.add_argument("--no-dimos", action="store_true", help="no fake DimOS planner (state.dimos null)")
    ap.add_argument("--fall-after", type=float, default=None, metavar="S",
                    help="fake a fall S s after start and S s after each recovery")
    ap.add_argument("--stance-warning", default=None, metavar="TEXT", help="state.stance.warning at link-up")
    ap.add_argument("--log", default=os.path.join(HERE, "mock_hub.log"))
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(args.log, mode="w")])
    import signal
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
    try:
        asyncio.run(main_async(args))
    except KeyboardInterrupt:
        pass
    finally:
        for c in CHILDREN:  # never leave the Bonjour advert behind
            c.terminate()


if __name__ == "__main__":
    main()
