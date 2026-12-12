# DimOS upstream notes (draft only, nothing filed)

Patches target dimos 0.0.14 (PyPI, cp312). Each patch is a diff against the 0.0.14 wheel (paths relative to
site-packages, `-p1`), applied by `scripts/apply_patches.sh`.

## Worth upstreaming

**0004 `go2-publish-lowstate-port`** (real + sim). Strongest candidate. `GO2Connection` caches lowstate but
never exposes it on the bus, so no other module can see battery/IMU/motors without an RPC poll.

> Title: GO2Connection: publish lowstate on an `Out[LowStateMsg]` port
>
> `GO2Connection._on_lowstate` stores the message in `_latest_lowstate` only. Add `lowstate: Out[LowStateMsg]`
> and publish in `_on_lowstate` so blueprints can subscribe to battery, IMU and motor state without polling
> `get_battery_soc`. Two lines, no behaviour change for blueprints that do not wire the port.

**0001 + 0002 + 0003 (joints stream in the MuJoCo sim)**, as one PR. Needs cleanup first:

> Title: MuJoCo sim: stream joint angles through `lowstate_stream` (it currently emits nothing)
>
> `MujocoConnection.lowstate_stream()` returns `empty()`, so anything that consumes lowstate (battery, gait
> mirroring in a viewer) gets nothing in sim. Add a `joints` shared-memory channel (`write_joints` /
> `read_joints`, seq slot 5), write `data.qpos` each sim step, and emit a lowstate-shaped message with motor
> `q` for the 12 leg joints.

Weak points to fix before sending (do not upstream as-is):
- Hardcodes 12 joints and `qpos[7:19]` (Go1/Go2 layout), seq slot 5, a 20-float buffer.
- Fakes the rest of lowstate: `soc` 100 forever, zero IMU rpy, zero temperatures. A consumer cannot tell it is fake.
- The import of `LowStateMsg` in `mujoco_connection.py` is out of isort order.
- Needs a test; DimOS sim tests were not run against this.

## Keep local

Nothing is strictly local-only, and none of the four is required by go2hub, go2agent or go2dimos: the navigation
glue runs on pristine 0.0.14. 0001-0003 exist for mirroring the dog's gait from joint angles in a sim viewer.
