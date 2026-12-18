"""Dog links: RealLink (one WebRTC connection to the Go2) and ReplayLink
(fake dog that plays a capture file). Both feed a sink:

    sink.on_topic(ts, topic, data)   state topics (dicts as the dog sends them)
    sink.on_lidar(ts, meta, raw)     voxel map metadata + LZ4 bytes
    sink.on_video(ts, jpeg)          JPEG frames, at most `jpeg_fps`
    sink.on_link(up)                 transport up/down

and take sport commands through `send(name, params)`.

RealLink never sends a sport command unless allow_motion=True. Read-only is
the default for the hub, the capture tool and every agent run.
"""
import asyncio
import math
import io
import json
import logging
import os
import random
import time

from . import capfile
from .config import SPORT_TOPIC, TOPIC_LIDAR, TOPICS_EXTRA, TOPICS_STATE, sport_table

log = logging.getLogger("go2hub.link")


class _RawLidar:
    """Stand-in for the driver's LiDAR decoder: keep the compressed bytes and
    decode later (hub) or store them (capture)."""

    def decode(self, compressed_data, data):
        return {"raw": bytes(compressed_data)}


class LowBattery(RuntimeError):
    pass


AVOID_TOPIC = "rt/api/obstacles_avoid/request"
AVOID_API = {"SWITCH_SET": 1001, "SWITCH_GET": 1002, "MOVE": 1003, "USE_REMOTE_COMMAND_FROM_API": 1004}


JOY_TOPIC = "rt/wirelesscontroller"
# Stick value = speed / full-stick speed. What full stick means on the dog is
# UNVERIFIED; these defaults assume a fast dog so a capped command gives a
# small stick (slow and safe if the guess is high). Tune with env.
JOY_FULL = {"vx": float(os.environ.get("GO2HUB_JOY_FULL_VX", 2.5)),
            "vy": float(os.environ.get("GO2HUB_JOY_FULL_VY", 1.0)),
            "wz": float(os.environ.get("GO2HUB_JOY_FULL_WZ", 3.0))}


def _stick(v: float, full: float) -> float:
    return max(-1.0, min(1.0, v / full))


def joy(vx: float, vy: float, wz: float) -> dict:
    """Body velocity -> virtual remote. Signs from the library example
    (examples/go2/data_channel/obstacles_avoid): forward ly +, strafe left lx -,
    turn left rx +."""
    return {"lx": round(-_stick(vy, JOY_FULL["vy"]), 4), "ly": round(_stick(vx, JOY_FULL["vx"]), 4),
            "rx": round(_stick(wz, JOY_FULL["wz"]), 4), "ry": 0.0, "keys": 0}


def route(name: str, params, cmds: dict, move_via: str) -> list[tuple[str, int | None, dict | None]]:
    """Hub command -> [(topic, api_id, parameter)] on the wire.

    move_via "sport": Move = sport 1008 {x, y, z}.
    move_via "avoid": Move = obstacles_avoid MOVE 1003 {x, y, yaw, mode: 0}
    (unitree_sdk2_python ObstaclesAvoidClient.Move), StopMove = avoid MOVE 0
    then sport StopMove 1003, ApiControl = USE_REMOTE_COMMAND_FROM_API 1004.
    """
    if name == "Move" and move_via == "joystick":
        return [(JOY_TOPIC, None, joy(params["x"], params["y"], params["z"]))]
    if name == "StopMove" and move_via == "joystick":
        return [(JOY_TOPIC, None, joy(0.0, 0.0, 0.0)), (SPORT_TOPIC, cmds["StopMove"], None)]
    if name == "Move" and move_via == "avoid":
        return [(AVOID_TOPIC, AVOID_API["MOVE"], {"x": params["x"], "y": params["y"], "yaw": params["z"], "mode": 0})]
    if name == "StopMove" and move_via == "avoid":
        return [(AVOID_TOPIC, AVOID_API["MOVE"], {"x": 0.0, "y": 0.0, "yaw": 0.0, "mode": 0}),
                (SPORT_TOPIC, cmds["StopMove"], None)]
    if name == "ApiControl":
        if move_via != "avoid" and params["on"]:
            return []  # off always goes out: never leave the dog's remote locked out after a route change
        return [(AVOID_TOPIC, AVOID_API["USE_REMOTE_COMMAND_FROM_API"], {"is_remote_commands_from_api": bool(params["on"])})]
    if name == "AvoidSwitch":
        return [(AVOID_TOPIC, AVOID_API["SWITCH_SET"], {"enable": bool(params["enable"])})]
    return [(SPORT_TOPIC, cmds[name], params)]


def parse_enable(obj, depth=0):
    """Find the `enable` bool in a SWITCH_GET answer (data may be a JSON string)."""
    if depth > 5:
        return None
    if isinstance(obj, str) and obj[:1] in "{[":
        try:
            obj = json.loads(obj)
        except ValueError:
            return None
    if isinstance(obj, dict):
        if isinstance(obj.get("enable"), bool):
            return obj["enable"]
        for v in obj.values():
            r = parse_enable(v, depth + 1)
            if r is not None:
                return r
    return None


class _MoveVia:
    """Shared avoid state + route choice. move_via_opt: auto | avoid | sport."""
    move_via_opt = "auto"
    avoid = None  # obstacle avoidance on the dog: True / False / None (unknown)

    @property
    def move_via(self) -> str:
        if self.move_via_opt == "auto":
            return "avoid" if self.avoid is True else "sport"
        return self.move_via_opt


_RSSI_KEYS = ("rssi", "signal_strength", "wifi_signal", "signal_level", "dbm")


def find_rssi(obj, depth=0):
    """First numeric value under an RSSI-like key, searched recursively."""
    if depth > 4:
        return None
    if isinstance(obj, str) and obj[:1] in "{[":
        try:
            obj = json.loads(obj)  # rt/multiplestate carries a JSON string
        except ValueError:
            return None
    if isinstance(obj, dict):
        for k, v in obj.items():
            if any(r in str(k).lower() for r in _RSSI_KEYS) and isinstance(v, (int, float)) and not isinstance(v, bool):
                return float(v)
        for v in obj.values():
            r = find_rssi(v, depth + 1)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj[:32]:
            r = find_rssi(v, depth + 1)
            if r is not None:
                return r
    return None


class LinkStats:
    """dog_link block of the state message. rtt from heartbeat send -> answer
    (the robot answers every 2 s heartbeat); loss from aiortc inbound-rtp
    video stats over a 2 s window; rssi only if a topic carries it."""

    def __init__(self):
        self.rtt_ms = None  # heartbeat
        self.rtt_ice_ms = None  # ICE consent check on the nominated candidate pair (every ~5 s)
        self.loss_pct = None
        self.rssi_dbm = None
        self.network = None  # public_network_status answer, e.g. NetworkStatus.ON_WIFI_CONNECTED
        self._hb_sent = None
        self._prev = None  # (lost, received)

    def hb_sent(self):
        self._hb_sent = time.monotonic()

    def hb_answer(self):
        if self._hb_sent is not None:
            dt = time.monotonic() - self._hb_sent
            if dt < 2.0:
                self.rtt_ms = round(dt * 1000, 1)
            self._hb_sent = None

    def rtp(self, lost: int, received: int):
        if self._prev is not None:
            dl, dr = lost - self._prev[0], received - self._prev[1]
            if dl + dr > 0:
                self.loss_pct = round(100.0 * max(dl, 0) / (max(dl, 0) + dr), 2)
        self._prev = (lost, received)

    def as_dict(self, video_fps):
        ice = self.rtt_ice_ms is not None
        return {"rtt_ms": self.rtt_ice_ms if ice else self.rtt_ms, "loss_pct": self.loss_pct,
                "video_fps": round(video_fps, 1), "rssi_dbm": self.rssi_dbm,
                "rtt_src": "ice" if ice else ("heartbeat" if self.rtt_ms is not None else None)}


class RealLink(_MoveVia):
    def __init__(self, ip: str | None, aes_key: str | None, sink, *, allow_motion=False, table="normal",
                 jpeg_fps=15.0, jpeg_quality=80, video=True, lidar=True, min_soc=15, extra_topics=(),
                 move_via="auto"):
        self.move_via_opt = move_via
        self.override, self.ip, self.ip_source = ip, ip, None  # ip=None: discover (discover.py)
        self._key, self.sink = aes_key, sink
        self.allow_motion = allow_motion
        self.cmds = sport_table(table)
        self.jpeg_dt = 1.0 / jpeg_fps
        self.jpeg_quality = jpeg_quality
        self.want_video, self.want_lidar = video, lidar
        self.min_soc = min_soc
        self.extra_topics = tuple(extra_topics)
        self.conn = None
        self.connected = False
        self.soc = None
        self.temps = None
        self.fps_in = 0.0
        self.frames_in = 0
        self.blocked = 0  # sport commands refused because allow_motion is off
        self.stats = LinkStats()
        self._tasks: list[asyncio.Task] = []

    def __repr__(self):  # keep the key out of any repr
        return f"RealLink(ip={self.ip!r}, connected={self.connected})"

    # connection ------------------------------------------------------------
    async def connect(self) -> None:
        from unitree_webrtc_connect.webrtc_driver import UnitreeWebRTCConnection, WebRTCConnectionMethod

        from .discover import find_dog, save_last

        ip, src = await asyncio.to_thread(find_dog, self.override)
        if ip is None:
            raise ConnectionError("dog not found (unitree.lan, multicast, ~/.go2hub_dog)")
        if ip != self.ip:
            log.info("dog at %s (via %s)", ip, src)
        self.ip, self.ip_source = ip, src
        conn = UnitreeWebRTCConnection(WebRTCConnectionMethod.LocalSTA, ip=self.ip, aes_128_key=self._key)
        self.conn = conn
        await conn.connect()
        conn.set_on_disconnect_callback(self._lost)
        dc = conn.datachannel
        dc.decoder = _RawLidar()
        self.stats = LinkStats()
        self._hook_heartbeat(dc)

        soc_seen = asyncio.Event()

        def on_msg(msg):
            ts = time.time()
            topic, data = msg.get("topic"), msg.get("data")
            if topic == TOPIC_LIDAR:
                if isinstance(data, dict) and isinstance(data.get("data"), dict):
                    meta = {k: v for k, v in data.items() if k != "data"}
                    self.sink.on_lidar(ts, meta, data["data"]["raw"])
                return
            if topic in TOPICS_EXTRA:
                r = find_rssi(data)
                if r is not None:
                    self.stats.rssi_dbm = r
            if topic in ("rt/lf/lowstate", "rt/lf/sportmodestate"):  # field + rate survey, once per connection
                sv = self.__dict__.setdefault("_survey", {})
                n = sv.setdefault(topic, [0, time.monotonic(), False])
                n[0] += 1
                if n[0] == 1:
                    log.info("%s sample: %s", topic, json.dumps(data, default=str)[:2500])
                if not n[2] and time.monotonic() - n[1] >= 10.0:
                    n[2] = True
                    log.info("%s rate: %.1f Hz", topic, (n[0] - 1) / (time.monotonic() - n[1]))
            if topic == "rt/lf/lowstate":
                try:
                    self.soc = data["bms_state"]["soc"]
                    soc_seen.set()
                except (KeyError, TypeError):
                    pass
                self.temps = read_temps(data)
                if not getattr(self, "_low_fields_logged", False):  # which joint fields the dog really sends (torque?)
                    self._low_fields_logged = True
                    ms = data.get("motor_state") if isinstance(data, dict) else None
                    log.info("lowstate fields: top %s; motor_state[%s] %s; motor 0 %s",
                             sorted(data)[:40] if isinstance(data, dict) else type(data).__name__,
                             len(ms) if isinstance(ms, list) else "-",
                             sorted(ms[0]) if isinstance(ms, list) and ms and isinstance(ms[0], dict) else "-",
                             json.dumps(ms[0])[:300] if isinstance(ms, list) and ms else "-")
            self.sink.on_topic(ts, topic, data)

        for t in dict.fromkeys(TOPICS_STATE + TOPICS_EXTRA + self.extra_topics):
            dc.pub_sub.subscribe(t, on_msg)
        try:
            await asyncio.wait_for(soc_seen.wait(), 4.0)
        except asyncio.TimeoutError:
            log.warning("no lowstate within 4 s; battery unknown")
        # No battery limit on the link: a low dog still has to be driven home; the dog lies down by itself.

        if self.want_lidar:
            try:
                await dc.disableTrafficSaving(True)
            except Exception:
                log.warning("disableTrafficSaving failed", exc_info=True)
            dc.pub_sub.subscribe(TOPIC_LIDAR, on_msg)
            try:  # 12-17: the dog booted with its LiDAR off (0 Hz, video + state fine): switch it on every link-up
                dc.pub_sub.publish_without_callback("rt/utlidar/switch", "on")
            except Exception:
                log.warning("lidar switch on failed", exc_info=True)
        if self.want_video:
            conn.video.switchVideoChannel(True)
            track = next(t.receiver.track for t in conn.pc.getTransceivers() if t.kind == "video")
            self._tasks.append(asyncio.create_task(self._video(track)))
        self._tasks.append(asyncio.create_task(self._rtp_stats()))
        await self.query_avoid()
        save_last(self.ip)
        self.connected = True
        if self.avoid is not True:  # 12-17: avoidance must be on; after a reboot the dog came up without it
            log.info("obstacle avoidance %s at link-up: switching it on", self.avoid)
            self.send("AvoidSwitch", {"enable": True})
        self.sink.on_link(True)

    def _hook_heartbeat(self, dc):
        """Time heartbeat send -> answer without touching the library files:
        wrap the instance attributes the heartbeat object calls."""
        hb, st = dc.heartbeat, self.stats
        pub, ans = hb.publish, hb.handle_response

        def publish(topic, data=None, msg_type=None):
            st.hb_sent()
            return pub(topic, data, msg_type)

        def handle_response(msg):
            st.hb_answer()
            return ans(msg)

        hb.publish, hb.handle_response = publish, handle_response
        ns = dc.rtc_inner_req.network_status
        ns_handle = ns.handle_response

        def ns_response(info):
            if isinstance(info, dict):
                st.network = info.get("status")
                r = find_rssi(info)
                if r is not None:
                    st.rssi_dbm = r
            return ns_handle(info)

        ns.handle_response = ns_response

    async def _rtp_stats(self):
        while True:
            await asyncio.sleep(2.0)
            try:
                pc = self.conn.pc
                report = dict(await pc.getStats())
                for t in pc.getTransceivers():  # the ICE transport's own report carries candidate pairs
                    try:
                        report.update(await t.receiver.transport.transport.getStats())
                    except Exception:
                        pass
                for s in report.values():
                    kind = getattr(s, "type", None)
                    if kind == "inbound-rtp" and getattr(s, "kind", None) == "video":
                        self.stats.rtp(int(s.packetsLost or 0), int(s.packetsReceived or 0))
                    elif kind == "candidate-pair" and getattr(s, "nominated", False):
                        rtt = getattr(s, "currentRoundTripTime", None)
                        if rtt is not None:
                            self.stats.rtt_ice_ms = round(rtt * 1000, 1)
            except Exception:
                log.debug("stats failed", exc_info=True)

    def link_stats(self) -> dict:
        return self.stats.as_dict(self.fps_in)

    def _lost(self, reason):
        log.warning("link lost: %s", reason)
        self.connected = False
        self.sink.on_link(False)

    async def disconnect(self) -> None:
        for t in self._tasks:
            t.cancel()
        self._tasks.clear()
        was = self.connected
        self.connected = False
        if self.conn is not None:
            try:
                await self.conn.disconnect()
            except Exception:
                log.warning("disconnect error", exc_info=True)
            self.conn = None
        if was:
            self.sink.on_link(False)

    async def run_forever(self, retry_s=5.0) -> None:
        """Hub mode: keep one connection up; reconnect after loss."""
        from unitree_webrtc_connect.unitree_auth import RobotBusyError

        while True:
            if not self.connected:
                try:
                    await self.disconnect()
                    await self.connect()
                    log.info("link up to %s", self.ip)
                except LowBattery as e:  # stay up (app/cockpit keep working), retry: the dog may go on the charger
                    log.error("%s; retry in 30 s", e)
                    await asyncio.sleep(30)
                    continue
                except RobotBusyError:
                    log.warning("dog busy (another WebRTC client, e.g. the Unitree app); retry in 10 s")
                    await asyncio.sleep(10)
                    continue
                except Exception as e:
                    log.warning("connect failed: %s; retry in %.0f s", type(e).__name__, retry_s)
                    await asyncio.sleep(retry_s)
                    continue
            await asyncio.sleep(0.5)

    # video -------------------------------------------------------------------
    async def _video(self, track) -> None:
        last_jpeg = 0.0
        encoding = False
        win_t, win_n = time.time(), 0

        def encode(img):
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=self.jpeg_quality)
            return buf.getvalue()

        async def enc_and_send(frame, ts):
            nonlocal encoding
            try:
                jpeg = await asyncio.to_thread(encode, frame.to_image())
                self.sink.on_video(ts, jpeg)
            finally:
                encoding = False

        while True:
            frame = await track.recv()
            now = time.time()
            self.frames_in += 1
            win_n += 1
            if now - win_t >= 2.0:
                self.fps_in = win_n / (now - win_t)
                win_t, win_n = now, 0
            if not encoding and now - last_jpeg >= self.jpeg_dt:
                encoding = True
                last_jpeg = now
                asyncio.create_task(enc_and_send(frame, now))

    # commands ----------------------------------------------------------------
    async def query_avoid(self) -> None:
        """Read-only: obstacles_avoid SWITCH_GET (1002)."""
        try:
            ans = await self.request(AVOID_TOPIC, AVOID_API["SWITCH_GET"])
            self.avoid = parse_enable(ans.get("data") if isinstance(ans, dict) else ans)
            self.avoid_answer = ans
            log.info("obstacle avoidance on the dog: %s -> moves via %s", self.avoid, self.move_via)
        except Exception as e:
            log.warning("avoid SWITCH_GET failed: %s", type(e).__name__)
            self.avoid = None

    def send(self, name: str, params: dict | None) -> None:
        """Every command that changes the dog (motion or setting) goes through here."""
        if not self.allow_motion:
            self.blocked += 1
            log.info("BLOCKED %s (read-only; start with --allow-motion)", name)
            return
        if not self.connected or self.conn is None:
            return
        from unitree_webrtc_connect.constants import DATA_CHANNEL_TYPE

        for topic, api_id, param in route(name, params, self.cmds, self.move_via):
            if api_id is None:  # plain topic publish (virtual remote), not a request
                try:
                    self.conn.datachannel.pub_sub.publish_without_callback(topic, param)
                except ConnectionError as e:
                    log.warning("%s not sent: %s", name, e)
                continue
            payload = {"header": {"identity": {"id": int(time.time() * 1000) % 2147483648 + random.randint(0, 1000),
                                               "api_id": api_id}},
                       "parameter": json.dumps(param) if param is not None else ""}
            try:
                self.conn.datachannel.pub_sub.publish_without_callback(topic, payload, DATA_CHANNEL_TYPE["REQUEST"])
            except ConnectionError as e:
                log.warning("%s not sent: %s", name, e)
        if name == "AvoidSwitch":
            asyncio.get_running_loop().create_task(self._requery_avoid())

    async def _requery_avoid(self):
        await asyncio.sleep(0.5)
        await self.query_avoid()

    async def request(self, topic: str, api_id: int, parameter=None, timeout=3.0):
        """Request/response on a non-sport api (used for read-only queries)."""
        return await self.conn.datachannel.pub_sub.publish_request_new(
            topic, {"api_id": api_id, **({"parameter": parameter} if parameter is not None else {})}, timeout=timeout)

    async def sport_request(self, api_id: int, parameter, timeout=5.0) -> dict:
        """Catalog action (go2hub/actions.py) with the dog's reply code.
        Same gate as send(): nothing goes out without --allow-motion."""
        if not self.allow_motion:
            self.blocked += 1
            log.info("BLOCKED action api %s (read-only; start with --allow-motion)", api_id)
            return {"status": "blocked", "reason": "hub is read-only (no --allow-motion)"}
        if not self.connected or self.conn is None:
            return {"status": "refused", "reason": "no link"}
        try:
            ans = await self.request(SPORT_TOPIC, api_id, parameter, timeout=timeout)
        except TimeoutError:
            return {"status": "timeout", "reason": f"no reply in {timeout:.0f} s"}
        except ConnectionError as e:
            return {"status": "refused", "reason": f"link: {e}"}
        try:
            code = int(ans["data"]["header"]["status"]["code"])
        except (KeyError, TypeError, ValueError):
            return {"status": "reply", "code": None, "reason": "reply without a status code"}
        return {"status": "reply", "code": code}


def view_state_topics(st: dict):
    """Hub state JSON (viewcap) -> the dog topics the hub reads. Roll/pitch are not in hub state: 0."""
    p, v = st.get("pose") or {}, st.get("vel") or {}
    x, y, z, yaw = (float(p.get(k, 0.0)) for k in ("x", "y", "z", "yaw"))
    sport = {"position": [x, y, z], "velocity": [v.get("vx", 0.0), v.get("vy", 0.0), 0.0],
             "yaw_speed": v.get("wz", 0.0), "mode": st.get("mode"), "body_height": st.get("body_height"),
             "imu_state": {"rpy": [0.0, 0.0, yaw]}}
    out = [("rt/lf/sportmodestate", sport),
           ("rt/utlidar/robot_pose", {"pose": {"position": {"x": x, "y": y, "z": z},
                                               "orientation": {"x": 0.0, "y": 0.0, "z": math.sin(yaw / 2),
                                                               "w": math.cos(yaw / 2)}}})]
    low = {}
    if st.get("battery_pct") is not None:
        low["bms_state"] = {"soc": st["battery_pct"]}
    if isinstance(st.get("joints"), list) and len(st["joints"]) == 12:
        low["motor_state"] = [{"q": q} for q in st["joints"]]
    if low:
        out.append(("rt/lf/lowstate", low))
    return out


class ReplayLink(_MoveVia):
    """Fake dog: plays a capture file in real time (looping), records commands."""

    def __init__(self, path, sink, *, speed=1.0, loop=True, table="normal", move_via="auto", avoid=None):
        self.path, self.sink, self.speed, self.loop = path, sink, speed, loop
        self.move_via_opt, self.avoid = move_via, avoid
        self.wire: list[tuple[str, int, dict | None]] = []  # routed commands, as they would go on the wire
        self.cmds = sport_table(table)
        self.sent: list[tuple[float, str, dict | None]] = []
        self.connected = False
        self.drop = False  # tests: simulate link loss
        self.fps_in = 0.0
        self.soc = None
        self.blocked = 0
        self.ip = f"replay:{path}"

    def link_stats(self) -> dict:
        # The capture has no live link to measure: rtt / loss / rssi are null in replay.
        return {"rtt_ms": None, "loss_pct": None, "video_fps": round(self.fps_in, 1), "rssi_dbm": None, "rtt_src": None}

    def send(self, name, params):
        wire = route(name, params, self.cmds, self.move_via)  # raises on an unknown command
        if self.connected:
            if name == "ApiControl" and not wire:
                return  # no-op on the sport route
            self.sent.append((time.monotonic(), name, params))
            self.wire += wire
            if name == "AvoidSwitch":
                self.avoid = bool(params["enable"])

    async def sport_request(self, api_id: int, parameter, timeout=5.0) -> dict:
        """Fake dog reply for a catalog action: ~0.15 s, code 0 if the id is in
        the table the fake dog speaks (GO2HUB_REPLAY_DOG_TABLE, default the
        hub's action table, mcf), else 3203 (not implemented, like a real RPC
        server). GO2HUB_REPLAY_REJECT ("name:code,...", catalog names) forces
        codes for UI tests."""
        if not self.connected:
            return {"status": "refused", "reason": "no link"}
        self.sent.append((time.monotonic(), f"api:{api_id}", parameter))
        self.wire.append((SPORT_TOPIC, api_id, parameter))
        await asyncio.sleep(0.15)
        from .actions import BY_NAME

        normal, mcf = sport_table("normal"), sport_table("mcf")
        forced = {}
        for part in os.environ.get("GO2HUB_REPLAY_REJECT", "").split(","):
            if ":" in part:
                n, c = part.split(":", 1)
                forced[n.strip()] = int(c)
        for n, code in forced.items():
            cmd = BY_NAME.get(n)
            if cmd and api_id in {normal.get(cmd.normal), mcf.get(cmd.mcf)} - {None}:
                return {"status": "reply", "code": code}
        dog = mcf if os.environ.get("GO2HUB_REPLAY_DOG_TABLE", os.environ.get("GO2HUB_ACTION_TABLE", "mcf")) == "mcf" else normal
        return {"status": "reply", "code": 0 if api_id in dog.values() else 3203}

    def set_drop(self, drop: bool):
        self.drop = drop
        self.connected = not drop
        self.sink.on_link(not drop)

    async def run_forever(self) -> None:
        self.connected = True
        self.sink.on_link(True)
        while True:
            t0_wall, t0_cap = time.monotonic(), None
            win_t, win_n = time.monotonic(), 0
            for ts, kind, obj in capfile.read(self.path):
                if t0_cap is None:
                    t0_cap = ts
                delay = (ts - t0_cap) / self.speed - (time.monotonic() - t0_wall)
                if delay > 0:
                    await asyncio.sleep(delay)
                if self.drop:
                    continue
                now = time.time()
                if kind == capfile.TOPIC:
                    if obj["topic"] == "rt/lf/lowstate":
                        try:
                            self.soc = obj["data"]["bms_state"]["soc"]
                        except (KeyError, TypeError):
                            pass
                    if obj["topic"] == "hub/state":  # a viewcap recording: rebuild the dog topics
                        for topic, data in view_state_topics(obj["data"]):
                            self.sink.on_topic(now, topic, data)
                    else:
                        self.sink.on_topic(now, obj["topic"], obj["data"])
                elif kind == capfile.HUBLIDAR:
                    self.sink.on_lidar(now, {"prepacked": True}, obj)
                elif kind == capfile.LIDAR:
                    self.sink.on_lidar(now, *obj)
                elif kind == capfile.VIDEO:
                    win_n += 1
                    if time.monotonic() - win_t >= 2.0:
                        self.fps_in = win_n / (time.monotonic() - win_t)
                        win_t, win_n = time.monotonic(), 0
                    self.sink.on_video(now, obj)
            if not self.loop:
                break
            await asyncio.sleep(0.05)
        self.connected = False
        self.sink.on_link(False)

    async def disconnect(self):
        pass


def read_joints(d) -> list | None:
    """12 joint angles (rad) from rt/lf/lowstate motor_state[i].q, Unitree motor order FR, FL, RR, RL x (hip, thigh,
    calf) (contract: docs/PROTOCOL.md "joints"). None unless all 12 are finite numbers. UNVERIFIED on the Air."""
    ms = d.get("motor_state") if isinstance(d, dict) else None
    if not isinstance(ms, list) or len(ms) < 12:
        return None
    q = [m.get("q") if isinstance(m, dict) else None for m in ms[:12]]
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in q):
        return None
    return [round(float(v), 4) for v in q]


def read_temps(d) -> dict | None:
    """Temperatures from rt/lf/lowstate (field names per Unitree LowState_; UNVERIFIED on the Air): motor_state[i].temperature
    (12 joints), plus any *ntc* / *temperature* numbers in bms_state and the top level (battery / board)."""
    if not isinstance(d, dict):
        return None
    out = {}
    ms = d.get("motor_state")
    if isinstance(ms, list):
        t = [m.get("temperature") for m in ms[:12] if isinstance(m, dict) and isinstance(m.get("temperature"), (int, float))]
        if t:
            i = max(range(len(t)), key=t.__getitem__)
            out["motor_max_c"], out["motor_hot_joint"], out["motors_c"] = t[i], i, t
    def nums(src, prefix):
        for k, v in (src or {}).items():
            if "ntc" in k.lower() or "temp" in k.lower():
                vals = v if isinstance(v, list) else [v]
                vals = [x for x in vals if isinstance(x, (int, float))]
                if vals:
                    out[f"{prefix}{k}"] = max(vals)
    if isinstance(d.get("bms_state"), dict):
        nums(d["bms_state"], "bms_")
    nums({k: v for k, v in d.items() if k not in ("motor_state", "bms_state")}, "")
    return out or None

