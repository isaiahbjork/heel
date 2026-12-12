# go2hub

One WebRTC link to the Go2, shared over HTTP / WebSocket / Bonjour so the phone app, DimOS and debug tools see video, LiDAR and state at once. Contract: docs/PROTOCOL.md.

## Run

```sh
# from the repo root
go2hub/rebuild_venv.sh                                   # once, or after the venv was deleted
.venv-cam/bin/python -m go2hub                           # real dog, READ-ONLY (no sport command leaves the hub)
.venv-cam/bin/python -m go2hub --allow-motion            # real dog, motion on: operator + spotter only
.venv-cam/bin/python -m go2hub --replay go2hub/captures/<file>.cap   # fake dog, loops the capture
.venv-cam/bin/python -m go2hub.fakecap go2hub/captures/fake.cap      # synthetic capture, no dog needed
.venv-cam/bin/python -m go2hub.capture --seconds 60      # read-only capture of the real dog
.venv-cam/bin/python -m pytest -q go2hub/tests           # tests (replay + unit)
```

Before connecting to the real dog: close the Unitree app fully (the dog takes one WebRTC client; with the app open we get data but no video), make sure no other hub is running, battery >= 15 % (the hub drops the link and exits if lowstate soc < `--min-soc`, default 15). Ctrl-C releases the link.

Options / env: `--dog` / `GO2_IP` (override; default discovers the dog), `--port` / `GO2HUB_PORT` (8765), `--host` / `GO2HUB_HOST` (0.0.0.0), `--sport-table normal|mcf` / `GO2HUB_SPORT_TABLE`, caps `GO2HUB_CAP_VX` 0.5, `GO2HUB_CAP_VY` 0.3, `GO2HUB_CAP_WZ` 1.0, `--no-bonjour`. AES key: `~/.unitree_go2_aes.txt` (never printed or logged).

## What it does

- `link.py`: `RealLink` (unitree_webrtc_connect, `LocalSTA`), subscribes `rt/lf/sportmodestate`, `rt/utlidar/robot_pose`, `rt/lf/lowstate`, `rt/utlidar/voxel_map_compressed`; video from the receiver track, JPEG at <= 15 fps (Pillow; cv2 is not imported because its bundled libavdevice clashes with PyAV's). Reconnects after loss. `ReplayLink` plays a capture in real time and records sport commands.
- `server.py`: `/health`, `/video.mjpeg`, `/snapshot.jpg`, `WS /ws` (state 10 Hz, LiDAR ~5 Hz). Each WS client has its own 16-deep queue; a slow client drops its oldest items and does not stall the others.
- `safety.py`: one controller (free control to anyone, a `pilot` can always take it, a `viewer` cannot take it from a holder, handoff sends StopMove; the DimOS planner gets control only with a pilot's goal and loses it when the goal ends: PROTOCOL.md "Control rules v2"); move lease 300 ms; caps; e-stop from anyone = StopMove + Damp, latched until the controller clears it; link loss (transport down or no sportmodestate for 1 s) drops the lease, refuses moves, and the first thing on a new link is StopMove (+ Damp if the e-stop is latched).
- `lidar.py`: the library's native voxel decoder (LZ4 bit grid -> idx * resolution + origin), capped at 30k points by even stride, packed `GO2LIDR1` + uint32 + float64 + float16 xyz, little-endian.
- Actions: stand = StandUp 1004, sit = StandDown 1005 (lie down; not 1009 Sit, the trick pose), recovery = RecoveryStand 1006, balance = BalanceStand 1002.
- Sport table: every command the hub sends (1001-1006, 1008) has the same api_id in `SPORT_CMD` and `SPORT_CMD_MCF`, so the table choice does not change any hub command (`tests/test_safety.py::test_hub_commands_same_id_in_both_tables`). Whether the dog is in normal or MCF mode only matters for extra commands.

## Added 2026-12-10 (after v1)

- Dog discovery: `unitree.lan` -> multicast scanner -> `~/.go2hub_dog` (last good IP); `--robot-ip` overrides (`discover.py`).
- Pairing: with `--allow-motion` the hub prints a 6-digit code (`~/.go2hub_code`, 600); pilot `hello` must carry `code`; `hello_ack` reply; lockout after 5 wrong codes (`pairing.py`).
- `dog_link` in state (ICE / heartbeat RTT, video loss, fps, RSSI if any topic carries it), WS `ping` -> `pong`.
- Obstacle avoidance: SWITCH_GET on connect, `avoid` in state/health, `--move-via auto|avoid|sport`, `set_avoid` (paired pilot only). Details and sources in docs/PROTOCOL.md.

## Field mode: Mac + phone on the dog's Wi-Fi

No internet needed. The hub never calls Unitree's cloud at runtime: it connects with the local method
(LocalSTA, no account), and the AES key is read only from `~/.unitree_go2_aes.txt` (fetched once, with internet,
by the owner). The driver's cloud calls (token, public key, TURN server) belong to its Remote method, which the hub
does not use (test `test_no_cloud_at_runtime`).

1. Before leaving: the key file is on the Mac (`~/.unitree_go2_aes.txt`), the DimOS / hub venvs are built, the
   phone app is installed.
2. In the field: power the dog, join the Mac AND the phone to the dog's own Wi-Fi network (AP mode).
3. Start the hub as usual (`--allow-motion --port 8766 --host 0.0.0.0 ...`). Discovery tries `unitree.lan`,
   the multicast scan, then `192.168.12.1` (the dog's AP address; source `ap` in `/health`), then the last good IP.
   `--robot-ip 192.168.12.1` forces it.
4. Phone: Bonjour finds "go2hub on <Mac>" on the dog's network; otherwise enter the Mac's address on that
   network and port 8766.

UNVERIFIED on the Air: that it offers AP mode, its AP address (192.168.12.1 is the library's constant), whether
Bonjour/multicast pass on its AP, and video/LiDAR rates over it.

## Known gaps

- Pairing is the only auth: a 6-digit code over plain WS on the LAN (no TLS).
- `vel` is passed through from sportmodestate `velocity` (frame UNVERIFIED: odom vs body).
- Pose comes from `robot_pose` when fresh (same source as the LiDAR odom frame: UNVERIFIED), else sportmodestate position + IMU yaw.
- Phase 2 (DimOS talks to the hub, not the dog): a DimOS connection module that is a WS client with role `viewer`, takes control when it drives, and reads LiDAR frames from the same socket.

## Camera memory (go2mem)
`memory.py` + `coverage.py`: while the dog moves, ~1 camera frame/s (640 px JPEG + odom/M pose + MobileCLIP2-S2
embedding) into `go2hub/memory/<map or session>/` (cap 5000), a 10 cm "seen" grid in M (camera frustum ray-cast,
occluded by the merged map), tagged places saved with the map. WS `tag_place` / `untag_place` / `memory_query`,
HTTP `/memory/frame/<id>.jpg`, `/memory/places`, `/memory/coverage`, `/camera/latest.jpg?w=640`. Contract:
docs/PROTOCOL.md "Memory + agent". All work on one worker thread; the model runs on MPS.
