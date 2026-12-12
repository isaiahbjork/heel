# Heel

iPhone + Mac control for the Unitree Go2, with a Claude agent that can find things.

<p align="center">
  <img src="docs/find-the-ball.gif" width="300" alt="Asking the agent to find the ball: it checks its memory, drives to where it last saw a ball, looks through the camera and reports it (6x speed)">
</p>
<p align="center"><em>"Go find the ball": the agent checks spatial memory, plans viewpoints, walks the real dog there and confirms it on camera (6x speed).</em></p>

An iPhone app and a Mac hub for driving a Unitree Go2 over its local WebRTC link.

The hub holds the dog's single WebRTC connection and shares it over HTTP / WebSocket / Bonjour, so the phone
app, a browser cockpit, the DimOS planner and a Claude agent can all use the dog at the same time. Every safety
rule lives in the hub.

> **This drives a real robot.** Test with the hub's read-only mode and the replay / sim modes first. When motion
> is on, keep a spotter, keep clear space around the dog, and keep a hand on Stop / Kill (the phone app or the
> cockpit's Space / Esc). Several behaviours are marked UNVERIFIED in `docs/PROTOCOL.md`: they were not measured
> on a real dog. No warranty (see LICENSE).

| App home (real dog) | Go here on the live 3D LiDAR map | Mac cockpit (replay) |
|---|---|---|
| <img src="docs/screenshots/real-home.jpg" width="260"> | <img src="docs/screenshots/real-map-goal.jpg" width="260"> | <img src="docs/screenshots/cockpit-replay.jpg" width="260"> |

## What it does

- **Driving.** Two on-screen joysticks (phone) or keyboard / gamepad (cockpit); live MJPEG video; LiDAR points in
  3D. Moves are leased (300 ms without a new message = StopMove) and capped (vx 0.5, vy 0.3, wz 1.0 by default).
- **Sport commands.** Stand, lie down, sit, recovery and the Go2 trick / gait / setting commands as one catalog
  (`go2hub/actions.py`), each with a risk level; dangerous ones need a hold-to-confirm.
- **Safety.** One controller at a time, 6-digit pairing code before a phone can drive, Stop (tap: StopMove,
  latched), Kill (hold 1 s: StopMove + Damp, latched), fall auto-kill from IMU tilt, link-loss stop, read-only
  unless the hub runs with `--allow-motion`, battery floor.
- **Obstacle brake.** A hub-side brake on a 2D obstacle memory built from the dog's LiDAR: the footprint is swept
  along the commanded twist and speed ramps down to a stop near obstacles; reversing into space the LiDAR has not
  seen is capped. A "Tight" mode for hallways.
- **Teleop guard.** When the DimOS planner is connected, joystick moves are clamped against DimOS's costmap with a
  footprint sweep (`go2dimos/footprint_guard.py`); the hub brake is the fallback.
- **DimOS navigation.** Tap a point, DimOS (`dimos==0.0.14`) plans with its own costmap and A* on the hub's LiDAR
  stream and drives through the hub. Plan-only (dry run) and Drive modes; a stick touch takes control back at once.
  Stuck recovery when DimOS gives up: wait and replan, small rescan turns, a short checked back-up, then a clear
  failure reason (`go2dimos/recovery.py`).
- **Phone scan + localization.** The app streams ARKit LiDAR mesh points to the hub and sees an AprilTag
  (tag36h11 id 0) on the dog's back to align the phone's AR frame with the dog's odom. The phone scan becomes the
  base layer of one merged, saved map; the dog's live LiDAR wins wherever it looks. Maps reload and relocalize
  by tag or ICP. "Come to me" sends the dog to the phone.
- **Claude agent with spatial memory.** The hub stores about one camera frame per second while the dog moves, with
  pose and a local CLIP embedding (MobileCLIP2-S2), plus a "seen" coverage grid and tagged places. The agent
  (`go2agent/`) gets tools for the map image, camera frames, memory search, look-around turns, go-to, small nudges,
  clearance and object localization, and runs search tasks ("find the orange ball") from a chat in the app. A
  "found" must cite a live camera frame; the position comes from LiDAR / ground-plane geometry, not from the model.

The full message contract, with the reasons behind each rule, is in [`docs/PROTOCOL.md`](docs/PROTOCOL.md).

## Architecture

```mermaid
flowchart LR
  dog["Unitree Go2<br/>(WebRTC, LocalSTA)"]
  subgraph mac["Mac"]
    hub["go2hub<br/>link, safety, brake, fall,<br/>actions, merged map, memory"]
    dimos["go2dimos<br/>DimOS 0.0.14 costmap + A*,<br/>teleop guard, recovery"]
    agent["go2agent<br/>Claude tool loop"]
    cockpit["Browser cockpit<br/>(go2hub/web)"]
  end
  phone["iPhone app (ios/)<br/>drive, navigate, scan, ask"]
  claude[("Anthropic API")]

  dog <-->|"video, LiDAR, state / sport commands"| hub
  hub <-->|"WS role=planner: LiDAR, goals / moves, status"| dimos
  hub <-->|"WS role=agent"| agent
  agent <--> claude
  phone <-->|"HTTP + WS, Bonjour _go2hub._tcp"| hub
  cockpit <-->|"HTTP + WS"| hub
```

Only the hub talks to the dog. DimOS and the agent are hub clients that the hub starts and supervises as child
processes; neither can bypass the hub's lease, caps, brake, pairing or latches.

## Repository layout

| Path | What |
|---|---|
| `go2hub/` | The hub (Python, asyncio + aiohttp). `python -m go2hub`. Tests in `go2hub/tests/`. |
| `go2hub/web/` | Browser cockpit served by the hub at `/` (vanilla JS, vendored three.js). |
| `go2dimos/` | DimOS glue: hub link, planner, blueprint, teleop guard, stuck recovery, test doubles. |
| `go2agent/` | Claude agent: tools, prompt, detector, locate / goal snapping, chat persistence. |
| `go2scan/` | Phone-scan sim checks and the printable AprilTag (`go2scan/tag/`). |
| `ios/` | SwiftUI app (iOS 17, XcodeGen `project.yml`), `mock_hub.py`, Swift model checks. |
| `patches/` | Four small diffs against the dimos 0.0.14 wheel (sim joint stream, lowstate port). |
| `scripts/` | DimOS venv builder, patch applier, one-shot camera snapshot. |
| `docs/` | `PROTOCOL.md` and screenshots. |

## Requirements

- A Unitree Go2 on the same Wi-Fi network as the Mac (or the Mac and phone joined to the dog's own access point).
  Developed on a Go2 Air; other models are untested.
- macOS with [uv](https://docs.astral.sh/uv/) and Python 3.12. The camera-memory embedder uses Apple's MPS when
  present (CPU works but skips frames).
- Disk: the hub venv is about 1 GB (torch); the DimOS venv needs 10 GB free to build.
- For the app: Xcode with the iOS 17 SDK, [XcodeGen](https://github.com/yonaskolb/XcodeGen), an iPhone on iOS 17+.
  The phone scan needs an iPhone with LiDAR (ARKit scene reconstruction).

## Setup

### 1. Keys (bring your own; never commit them)

| File | What | Who reads it |
|---|---|---|
| `~/.unitree_go2_aes.txt` | The Go2's 128-bit AES key (32 hex characters). Needed on firmware >= 1.1.15. | go2hub only; never printed or logged |
| `~/.anthropic_api_key` | Your Anthropic API key. Optional: without it the agent reports `no_key`. | go2agent only; re-read every second |

```sh
chmod 600 ~/.unitree_go2_aes.txt ~/.anthropic_api_key
```

The hub uses the driver's local connection method only: no Unitree account and no cloud calls at runtime. How
to obtain the AES key for your dog is outside this repo.

### 2. Hub venv (hub + agent)

```sh
go2hub/rebuild_venv.sh          # creates .venv-cam from go2hub/requirements.txt, fetches the CLIP weights
```

### 3. DimOS venv (navigation; optional)

```sh
scripts/rebuild_venv.sh         # creates .venv: dimos==0.0.14 (PyPI, cp312) + torch + unitree_webrtc_connect,
                                # then applies patches/ with scripts/apply_patches.sh
scripts/apply_patches.sh .venv --check    # report patch state without changing anything
```

The patches are diffs against files in the installed `dimos` package (`patch -p1` in `site-packages`). The
script refuses any dimos version other than 0.0.14 and stops on a conflict. None of them is needed for
navigation: 0001-0003 stream joint angles in DimOS's MuJoCo sim, 0004 adds an unwired lowstate output port. See
`patches/UPSTREAM.md`. Never edit the venv by hand: change the patch and re-apply.

The hub finds this venv at `./.venv` (or set `GO2HUB_DIMOS_PY`).

### 4. Run the hub

Close the Unitree app first: the dog accepts one WebRTC client.

```sh
.venv-cam/bin/python -m go2hub                                  # real dog, read-only: nothing moves
.venv-cam/bin/python -m go2hub --allow-motion                   # motion on; prints a 6-digit pairing code
.venv-cam/bin/python -m go2hub --allow-motion --agent on        # + the Claude agent
.venv-cam/bin/python -m go2hub.fakecap /tmp/fake.cap --seconds 20
.venv-cam/bin/python -m go2hub --replay /tmp/fake.cap           # fake dog, no robot needed
.venv-cam/bin/python -m go2hub --sim go2scan/sim/lot_crossing.json   # kinematic sim dog (tests / app work)
```

Default port 8765 (`--port`, `GO2HUB_PORT`). The cockpit is at `http://localhost:8765/`. The dog is found by
`unitree.lan`, then a multicast scan, then the dog's AP address, then the last good IP; `--robot-ip` overrides.
DimOS starts in Plan-only mode (`--dimos dry|drive|off|none`); Drive needs the pairing code and a confirm in the
app. More options: `python -m go2hub --help` and `go2hub/README.md`.

### 5. Build the app

```sh
cd ios
# edit project.yml: set DEVELOPMENT_TEAM to your Apple team ID and PRODUCT_BUNDLE_IDENTIFIER to your own id
xcodegen generate
open Heel.xcodeproj             # run on your iPhone
```

Compile check without signing (no device, no Simulator):

```sh
xcodebuild -project ios/Heel.xcodeproj -scheme Heel -destination 'generic/platform=iOS' \
  CODE_SIGNING_ALLOWED=NO build
```

The app finds the hub over Bonjour (`_go2hub._tcp`) or takes `host:port`. Enter the pairing code the hub printed
to drive. `ios/mock_hub.py` is a small stand-in hub for UI work.

To place the phone in the dog's frame, print `go2scan/tag/go2-tag36h11-id0-120mm.pdf` at 100 %, check the black
square is 120 mm, and fix it flat on the dog's back with the HEAD arrow forward. The mount offset is in
`go2hub/phonescan.py` (`GO2SCAN_TAG_DX`, `GO2SCAN_TAG_DZ`).

## Tests

```sh
.venv-cam/bin/python -m pytest -q go2hub/tests go2agent/tests go2dimos/tests
bash ios/tests/agent_models_test.sh                 # Swift wire-model checks, runs on the Mac
.venv/bin/python -m go2dimos.tests.run_dimos_checks # needs the DimOS venv
```

The Python tests use replay captures generated on the fly, the sim dog and a scripted stand-in for Claude: no
robot, no API key, no network. A few tests run only against local real-dog recordings, which are not in this repo,
and skip otherwise.

## Known limits

- Pairing is the only authentication: a 6-digit code over plain WebSocket on the LAN, no TLS. Use a trusted network.
- One DimOS per machine (DimOS runs one zenoh coordinator per host); the hub refuses to start a second.
- Camera and LiDAR mount offsets, the Go2's turn deadband and several stopping distances are estimates; see the
  UNVERIFIED notes in `docs/PROTOCOL.md`.
- The agent uses one fixed Claude model (`MODEL` in `go2agent/agent.py`) and costs API credits per task.

## Credits

- [DimOS](https://github.com/dimensionalOS/dimos) by Dimensional (Apache-2.0) provides the navigation stack this
  project plugs into: costmap, A* planning, the local planner and the module system. Thank you to the
  Dimensional team.
- Thank you to [Dimensional](https://github.com/dimensionalOS/dimos) for the Unitree Go2 Air grant that made this
  project possible.
- [unitree_webrtc_connect](https://pypi.org/project/unitree_webrtc_connect/) for the Go2 WebRTC driver.
- [three.js](https://threejs.org) (MIT) for the cockpit's 3D view, and
  [AprilRobotics/apriltag-imgs](https://github.com/AprilRobotics/apriltag-imgs) (BSD-2-Clause) for the tag pattern.
- Third-party notices: [`NOTICE`](NOTICE).

## License

Apache License 2.0. Copyright 2026 Isaiah Bjorklund. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
