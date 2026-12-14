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

| App home (real dog) | Go here on the live 3D LiDAR map | Mac cockpit (real dog) |
|---|---|---|
| <img src="docs/screenshots/real-home.jpg" width="260"> | <img src="docs/screenshots/real-map-goal.jpg" width="260"> | <img src="docs/screenshots/cockpit-live.jpg" width="260"> |

## What it does

- **Driving.** Two on-screen joysticks (phone) or keyboard / gamepad (cockpit); live MJPEG video; LiDAR points in
  3D. Moves are leased (300 ms without a new message = StopMove) and capped (vx 0.5, vy 0.3, wz 1.0 by default).
- **Sport commands.** Stand, lie down, sit, recovery and the Go2 trick / gait / setting commands as one catalog
  (`go2hub/actions.py`), each with a risk level; dangerous ones need a hold-to-confirm.
- **Safety.** One controller at a time, 6-digit pairing code before a phone can drive, Stop (tap: StopMove,
  latched), Kill (hold 1 s: StopMove + Damp, latched), fall auto-kill from IMU tilt, link-loss stop, read-only
  unless the hub runs with `--allow-motion`. No battery cut-off in the hub: a low dog still has to be driven home,
  and the dog lies down by itself when it must.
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
  Trips get a route check: a big detour or a route mostly over unmapped floor stops for a look at the map first,
  a trip pauses only where it runs into never-seen floor, and a near goal behind a recorded wall or fence is not
  sent. After a sit the agent stands the dog with RiseSit (StandUp after lying down).
- **Agent harness.** A search sweeps the perimeter first (walls, fences, the edge of the known map), then the
  interior (`perimeter`). `gap_check` measures a narrow passage against the Go2's body and turns Tight mode on for
  the task when it fits (`set_tight`); `face` squares the dog up to a thing before a photo; `timeline` lists what
  the dog and the cameras saw. Spatial memory stores frames from every camera (dog, rider phone, Watch). No step,
  viewpoint or model-call caps: a task runs until it is done or someone presses Stop; the live cost is shown, and a
  cost cap is an optional env setting (`GO2AGENT_MAX_COST_USD`).
- **Live awareness.** `go_to` no longer blocks: it returns "driving" and Claude keeps thinking, then `wait()`s for
  arrival, news or a timeout. While a task runs, the hub runs a person detector (Watch's `/api/detect`) on the dog's
  and the rider phone's cameras and pushes live person cues (bearing, range, position; two consecutive hits needed),
  backfills the last 20 min of dog / rider memory frames in the background, and feeds a newer Watch sighting into the
  running Watch job as live news (`go2hub/personcues.py`). A Watch security job may say one firm trespass warning
  after the photo (at most two lines; never claims police unless the rule says so).
- **Getting unstuck.** An escape procedure after a stuck drive, clearance in 12 sectors (also in `look_around`),
  `frontiers()` to explore the edge of the known floor when the map is thin or a camera's position is unknown, and a
  report guard that asks for one escape try before giving up. Camera view points the agent learns are kept across
  hub restarts (`go2hub/camviews.py`); a camera's view estimate counts the detector's mislabels of the Go2 as dog
  sightings. The hub brake reports a real `stopped`, so DimOS recovery's back-up no longer gives up early.
- **Light.** The rider phone's torch as a flashlight (Drive and rider full screen; level kept across lens switches;
  the agent's `rider_light` in the dark) and the Go2's own LED brightness (UNVERIFIED on the dog).
- **30 fps, no caps.** Cameras pass every frame at full size by default; a client asks for a smaller or slower copy
  only for thumbnails.
- **3D Go2 model.** A rigged, decimated Unitree Go2 (MuJoCo Menagerie, BSD-3) stands in the LiDAR views of the
  cockpit (three.js, `go2hub/web/models/go2/`) and the app (SceneKit, `ios/Resources/Go2Model/`). The hub sends the
  12 joint angles and body roll / pitch / yaw in `state.joints` / `state.rpy`, so the model moves with the dog.
- **Full map in the cockpit.** The hub's accumulated LiDAR map (`GET /map/cloud`) is drawn muted under the live
  frame, with a Live only / Full map toggle, a saved-map menu with read-only preview, and a camera view switcher.
- **Fixed cameras via [Watch](https://github.com/isaiahbjork/watch).** Watch (separate project) registers USB / RTSP
  / MJPEG cameras with the hub (`go2hub/cameras.py`; the hub can start Watch itself, `go2hub/watchproc.py`). The
  cockpit and the app show them next to the dog camera (picture tiles on Home, full-screen view, Drive source
  menu), with detection boxes and event pins on the map. The cockpit (layout v2) shows every camera in a strip,
  enlarges the LiDAR view on demand and opens Watch in a side sheet; one hub proxies a Watch that runs many
  cameras. The agent can look through them too (`camera_view`,
  `camera_events`, `go2agent/extcams.py`).
- **Rules.** Standing orders in plain words ("nobody should be in the yard today; if someone is, send the dog to
  photograph them"): Watch checks its cameras around the clock and, when a rule fires, notifies or sends the dog,
  which plans the trip under its normal rules and photographs the thing from 2-3 m. Rules are listed, switched
  on / off and added from the cockpit's rules card and the app's Watch screen (`/watch/*` proxied through the hub).
- **Rider mode.** A second iPhone on the dog's back (Home > Rider) becomes extra sensors: its back (forward) and
  front (backward) cameras stream upright in any mount orientation as hardware H.264 at 30 fps (1080p by default,
  4K capture and 4K stills on request), with camera-app style zoom (pinch 0.5x-15x, pan, double tap for 1x) that
  switches ultrawide / wide / tele and crops the 4K frame. It speaks with an on-device Kokoro-82M voice
  (FluidAudio), and its microphone feeds the hub (`go2hub/rider.py`). The agent uses it for detail (`rider_photo`,
  `rider_zoom`) and can `say` a line and read what it `heard`. App details: `ios/README.md`.
- **Two-way dog audio.** Listen to the dog's mic and talk through its speaker from the app's Drive view and the
  cockpit, like a security camera (`go2hub/dogaudio.py`; the rider phone is the first mic + speaker, and a hardware
  one registers the same way).
- **Reports + PDF.** Every finished agent task (Ask or Watch) leaves a report: trigger snapshot, result, the dog's
  photos, the timeline (`go2hub/reports.py`, `GET /reports`, `GET /reports/<id>.pdf` via headless Chrome). The
  app's Watch screen lists them with tap-to-zoom photos and Export PDF, and posts local notifications when a rule
  fires and when a report is ready.

The full message contract, with the reasons behind each rule, is in [`docs/PROTOCOL.md`](docs/PROTOCOL.md).

## Architecture

```mermaid
flowchart LR
  dog["Unitree Go2<br/>(WebRTC, LocalSTA)"]
  subgraph mac["Mac"]
    hub["go2hub<br/>link, safety, brake, fall, actions,<br/>merged map, memory, joints,<br/>cameras, reports"]
    dimos["go2dimos<br/>DimOS 0.0.14 costmap + A*,<br/>teleop guard, recovery"]
    agent["go2agent<br/>Claude tool loop"]
    cockpit["Browser cockpit<br/>(go2hub/web)"]
    watch["Watch<br/>(separate repo)<br/>fixed cameras, rules"]
  end
  cams["USB / RTSP / MJPEG<br/>cameras"]
  phone["iPhone app (ios/)<br/>drive, navigate, scan, ask,<br/>cameras, rules, reports"]
  rider["Rider iPhone on the dog<br/>(same app, Rider mode)<br/>H.264 cameras, mic, voice"]
  claude[("Anthropic API")]

  dog <-->|"video, LiDAR, state / sport commands"| hub
  hub <-->|"WS role=planner: LiDAR, goals / moves, status"| dimos
  hub <-->|"WS role=agent"| agent
  agent <--> claude
  phone <-->|"HTTP + WS, Bonjour _go2hub._tcp"| hub
  cockpit <-->|"HTTP + WS"| hub
  cams --> watch
  rider <-->|"WS role=rider: frames, mic / speaker"| hub
  watch <-->|"register cameras, events / WS role=watch: agent_task;<br/>/watch/* rules proxy"| hub
```

Only the hub talks to the dog. DimOS, the agent and Watch are hub clients that the hub starts and supervises as
child processes; none of them can bypass the hub's lease, caps, brake, pairing or latches. Phones and browsers
reach the fixed cameras, rules and reports only through the hub (same pairing, same host:port).

## Repository layout

| Path | What |
|---|---|
| `go2hub/` | The hub (Python, asyncio + aiohttp). `python -m go2hub`. Tests in `go2hub/tests/`. |
| `go2hub/web/` | Browser cockpit served by the hub at `/` (vanilla JS, vendored three.js); Go2 model in `web/models/`. |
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

## Fixed cameras: Watch

[Watch](https://github.com/isaiahbjork/watch) (separate project, Apache-2.0) turns a fixed camera (USB webcam,
RTSP/MJPEG security camera) into a camera that can send the dog to look. It reads the dog's pose from the hub as a
viewer (for its ground calibration: an AprilTag on the dog's back, or clicked floor points), detects things on the
ground, and asks the hub's agent to go and check: `hello role:"watch"`, then one `agent_task` ("Watch camera 'yard'
saw ... at (x, y) ... go and look"). A `"watch"` client can only start tasks and cancel its own; the hub drops
anything else it sends, and a camera never interrupts a task a person started. The agent plans the trip under its
normal rules.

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
- [FluidAudio](https://github.com/FluidInference/FluidAudio) (Apache-2.0) and
  [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (Apache-2.0) for the Rider mode voice.
- [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) `unitree_go2` (Unitree Robotics,
  BSD-3-Clause) for the Go2 3D model.
- [unitree_webrtc_connect](https://pypi.org/project/unitree_webrtc_connect/) for the Go2 WebRTC driver.
- [three.js](https://threejs.org) (MIT) for the cockpit's 3D view, and
  [AprilRobotics/apriltag-imgs](https://github.com/AprilRobotics/apriltag-imgs) (BSD-2-Clause) for the tag pattern.
- Third-party notices: [`NOTICE`](NOTICE).

## License

Apache License 2.0. Copyright 2026 Isaiah Bjorklund. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
