"""Swept-footprint brake with obstacle memory: synthetic walls, real-like frames."""
import asyncio
import json
import math
import time

import numpy as np
import pytest

from go2hub.brake import (CLEAR, FULL_M, HALF_LEN, HALF_WID, REVERSE_CAP, STALE_CAP, STOP_BACK_M, STOP_M,
                          UNKNOWN_CAP, Brake, ramp)
from go2hub.config import Caps
from go2hub.memgrid import MEMORY_S, MemGrid, OCC, FREE, UNKNOWN
from go2hub.safety import Safety

GROUND = 0.0
P0 = {"x": 0.0, "y": 0.0, "z": 0.31, "yaw": 0.0}


def wall_x(x, y0=-0.6, y1=0.6, z0=0.1, z1=0.45, step=0.05):
    ys, zs = np.meshgrid(np.arange(y0, y1, step), np.arange(z0, z1, step))
    return np.column_stack((np.full(ys.size, x), ys.ravel(), zs.ravel()))


def wall_y(y, x0=-0.4, x1=0.4, z0=0.1, z1=0.45, step=0.05):
    xs, zs = np.meshgrid(np.arange(x0, x1, step), np.arange(z0, z1, step))
    return np.column_stack((xs.ravel(), np.full(xs.size, y), zs.ravel()))


def floor(x0, x1, y0, y1, step=0.05):
    xs, ys = np.meshgrid(np.arange(x0, x1, step), np.arange(y0, y1, step))
    return np.column_stack((xs.ravel(), ys.ravel(), np.zeros(xs.size)))


def around(r=3.0):
    return floor(-r, r, -r, r)


def brake_with(*frames, pose=P0, now=100.0):
    b = Brake()
    for k, pts in enumerate(frames):
        t = now - (len(frames) - 1 - k) * 0.1
        b.update(pts, t, pose, GROUND, t)
    return b


def lim(b, cmd):
    out = b.limit(*cmd)
    return out, b.info


def test_ramp():
    assert ramp(0.2, STOP_M) == 0 and ramp(STOP_M, STOP_M) == 0 and ramp(FULL_M, STOP_M) == 1
    assert ramp((STOP_M + FULL_M) / 2, STOP_M) == pytest.approx(0.5)


@pytest.mark.parametrize("gap,expect", [(1.5, 0.5), (CLEAR + 0.30, 0.0), (CLEAR + 0.675, 0.25)])
def test_forward_wall(gap, expect):
    b = brake_with(np.vstack((around(), wall_x(HALF_LEN + gap))))
    (vx, _, _), info = lim(b, (0.5, 0, 0))
    assert vx == pytest.approx(expect, abs=0.03)
    if expect < 0.5:
        assert info.active and info.dir == "front"


def test_rotation_always_allowed():
    b = brake_with(np.vstack((around(), wall_x(HALF_LEN + 0.1), wall_y(HALF_WID + 0.05))))
    (vx, vy, wz), _ = lim(b, (0, 0, 1.0))
    assert wz == 1.0


def test_reverse_cap_and_stop_distance():
    b = brake_with(around())
    (vx, _, _), info = lim(b, (-0.5, 0, 0))
    assert vx == pytest.approx(-REVERSE_CAP) and info.dir == "back"
    # wall behind: stops at 0.45 (+ clearance), not 0.35
    b = brake_with(np.vstack((around(), wall_x(-(HALF_LEN + CLEAR + 0.42)))))
    (vx, _, _), _ = lim(b, (-0.2, 0, 0))
    assert vx == 0.0
    b = brake_with(np.vstack((around(), wall_x(-(HALF_LEN + CLEAR + 0.42)))))
    (vx, _, _), _ = lim(b, (0.2, 0, 0))  # forward is free
    assert vx == 0.2


def test_reverse_into_unknown_crawls():
    b = brake_with(floor(-0.3, 3, -3, 3))  # nothing ever seen behind the dog
    (vx, _, _), info = lim(b, (-0.25, 0, 0))
    assert vx == pytest.approx(-UNKNOWN_CAP) and info.dir == "unknown"


def test_memory_reverse_blind():
    """Wall behind seen on the way in; later frames show only the front: still braked."""
    first = np.vstack((around(), wall_x(-(HALF_LEN + CLEAR + 0.3))))
    later = floor(0.4, 3, -3, 3)  # head looks forward only
    b = brake_with(first, later, later)
    (vx, _, _), info = lim(b, (-0.2, 0, 0))
    assert vx == 0.0 and info.dir == "back"


def test_line_of_sight_clears():
    g = MemGrid()
    g.integrate(np.vstack((around(), wall_x(1.5))), P0, GROUND, 10.0)
    i, j = g.idx(np.array([1.5]), np.array([0.0]))
    assert g.state(10.0)[i[0], j[0]] == OCC
    g.integrate(around(), P0, GROUND, 11.0)  # wall gone, floor visible there
    assert g.state(11.0)[i[0], j[0]] == FREE


def test_memory_expires():
    g = MemGrid()
    g.integrate(np.vstack((around(), wall_x(-1.0))), P0, GROUND, 10.0)
    i, j = g.idx(np.array([-1.0]), np.array([0.0]))
    assert g.state(10.0 + MEMORY_S - 1)[i[0], j[0]] == OCC
    assert g.state(10.0 + MEMORY_S + 1)[i[0], j[0]] != OCC


def test_window_follows_dog_and_keeps_memory():
    g = MemGrid()
    g.integrate(np.vstack((around(), wall_x(-1.0))), P0, GROUND, 10.0)
    far = {"x": 3.0, "y": 0.5, "z": 0.31, "yaw": 0.0}
    g.integrate(floor(2.5, 6, -2, 3), far, GROUND, 11.0)
    pts = g.occupied_points(11.0, -1.0, 0.0, 0.3)
    assert len(pts) > 0  # the wall at x = -1 is still remembered after recentring


def test_own_body_ignored():
    legs = np.array([[0.2, 0.1, 0.1], [-0.25, -0.1, 0.15], [0.3, 0.12, 0.2]])
    b = brake_with(np.vstack((around(), legs)))
    (vx, _, _), _ = lim(b, (0.5, 0, 0))
    assert vx == 0.5


def test_arc_sweep_sees_side_obstacle():
    # beside the straight path, but the left front corner swings into it within 0.6 s of a left turn
    post = np.array([[0.45, 0.38, z] for z in np.arange(0.1, 0.45, 0.05)])
    b = brake_with(np.vstack((around(), post)))
    (vx, _, _), _ = lim(b, (0.5, 0, 0))
    straight = vx
    (vx, _, wz), _ = lim(b, (0.5, 0, 1.0))  # turning left swings into the post
    assert straight == 0.5 and vx < 0.5


def test_stale_cap():
    b = Brake()
    b.update(around(), 99.0, P0, GROUND, 100.0)  # frame 1 s old
    (vx, vy, wz), info = lim(b, (0.5, 0, 0.5))
    assert vx == pytest.approx(STALE_CAP) and info.dir == "stale" and wz == 0.5


def test_limit_is_fast():
    rng = np.random.default_rng(1)
    clutter = np.column_stack((rng.uniform(-3, 3, 4000), rng.uniform(-3, 3, 4000), rng.uniform(0.1, 0.45, 4000)))
    clutter = clutter[np.hypot(clutter[:, 0], clutter[:, 1]) > 1.2]
    b = brake_with(np.vstack((around(), clutter)))
    t = time.perf_counter()
    for _ in range(20):
        b.limit(0.5, 0.1, 0.3)
        b.limit(-0.25, 0, 0)
    per = (time.perf_counter() - t) / 40
    assert per < 0.02, per


def test_safety_resend_rebrakes():
    sent, t = [], [0.0]
    k = {"v": 1.0}
    s = Safety(lambda n, p: sent.append((n, p)), lambda: t[0], Caps(), limiter=lambda vx, vy, wz: (vx * k["v"], vy, wz),
               resend_s=0.05)
    s.set_link(True)
    s.connect("a"); s.hello("a", "a", "pilot"); s.take_control("a")
    s.move("a", 0.4, 0, 0)
    k["v"] = 0.0
    t[0] += 0.06
    s.tick()
    moves = [p for n, p in sent if n == "Move"]
    assert moves[0]["x"] == 0.4 and moves[-1]["x"] == 0.0


def _wall_capture(path, wall_x_m):
    """Real-like capture: odom voxel grid 128 x 128 x 38 at 0.05 m, floor + a wall."""
    import lz4.block

    from go2hub import capfile

    w = capfile.Writer(path)
    nx, ny, nz, res = 128, 128, 38, 0.05
    origin = [-3.225, -3.225, -0.575]
    grid = np.zeros((nz, ny, nx), dtype=bool)
    iz0 = int(round((0.0 - origin[2]) / res))
    grid[iz0, :, :] = True  # floor
    ix = int(round((wall_x_m - origin[0]) / res))
    for z in np.arange(0.1, 0.45, res):
        iz = int(round((z - origin[2]) / res))
        for y in np.arange(-0.6, 0.6, res):
            grid[iz, int(round((y - origin[1]) / res)), ix] = True
    raw = np.packbits(grid, axis=2).tobytes()
    meta = {"origin": origin, "resolution": res, "src_size": len(raw), "frame_id": "odom", "width": [nx, ny, nz]}
    comp = lz4.block.compress(raw, store_size=False)
    for k in range(60):
        ts = 1000 + k * 0.05
        w.topic(ts, "rt/lf/sportmodestate", {"mode": 1, "body_height": 0.31, "position": [0, 0, 0.31],
                                               "velocity": [0, 0, 0], "yaw_speed": 0, "imu_state": {"rpy": [0, 0, 0]}})
        if k % 3 == 0:
            w.lidar(ts, meta, comp)
    w.close()


def test_hub_brake_and_grid_on_replay(tmp_path):
    import aiohttp
    import base64
    from aiohttp.test_utils import TestServer

    from go2hub.link import ReplayLink
    from go2hub.server import Hub

    path = tmp_path / "wall.cap"
    _wall_capture(path, HALF_LEN + CLEAR + 0.55)

    async def go():
        hub = Hub(mode="replay")
        link = ReplayLink(str(path), hub)
        hub.link = link
        srv = TestServer(hub.app())
        await srv.start_server()
        hub.start_loops()
        task = asyncio.create_task(link.run_forever())
        try:
            async with aiohttp.ClientSession() as http:
                ws = await http.ws_connect(srv.make_url("/ws"))
                await ws.send_json({"t": "hello", "name": "p", "role": "pilot"})
                await asyncio.sleep(0.8)
                await ws.send_json({"t": "take_control"})
                await ws.send_json({"t": "move", "vx": 0.5, "vy": 0, "wz": 0})
                await asyncio.sleep(0.15)
                st = grid = None
                end = time.monotonic() + 0.25
                while grid is None or time.monotonic() < end:
                    await ws.send_json({"t": "move", "vx": 0.5, "vy": 0, "wz": 0})  # keep the stick held
                    m = await ws.receive(timeout=2)
                    if m.type == aiohttp.WSMsgType.TEXT:
                        j = json.loads(m.data)
                        if j["t"] == "state":
                            st = j
                        elif j["t"] == "grid":
                            grid = j
                await ws.close()
                return st, grid, [p for _, n, p in link.sent if n == "Move"]
        finally:
            task.cancel()
            await hub.stop_loops()
            await srv.close()

    st, grid, moves = asyncio.run(go())
    assert st["brake"]["dir"] == "front" and st["brake"]["active"]
    assert st["brake"]["nearest_m"] == pytest.approx(0.55, abs=0.08)
    assert moves and 0.0 < moves[0]["x"] < 0.25, moves[0]
    data = np.frombuffer(base64.b64decode(grid["data"]), np.uint8).reshape(grid["h"], grid["w"])
    assert grid["res"] == 0.05 and (data == OCC).sum() > 10 and (data == FREE).sum() > 1000


# --- brake v3 fixes (v2 live failure 2026-12-10: "everything too close") ---------------

def test_slow_turn_does_not_spin_the_sweep():
    """v2 swept a fixed 1.1 m path at constant twist: at 0.08 m/s with a turn it spun the
    footprint in place and hit walls 0.5 m away on every side."""
    walls = np.vstack((wall_y(HALF_WID + 0.45, -1, 1), wall_y(-(HALF_WID + 0.45), -1, 1), wall_x(-(HALF_LEN + 0.5))))
    b = brake_with(np.vstack((around(), walls)))
    for cmd in ((0.08, 0, 0.8), (0.15, 0, 0.5), (0.3, 0.02, 0.2)):
        (vx, vy, wz), _ = lim(b, cmd)
        assert math.hypot(vx, vy) == pytest.approx(math.hypot(cmd[0], cmd[1]), rel=0.02), cmd


def test_wall_alongside_does_not_block_forward():
    """Something inside the side clearance beside the body (0.05 m off its side) does not stop
    driving forward past it; a wall running ahead just outside the clearance does not either."""
    b = brake_with(np.vstack((around(), wall_y(HALF_WID + 0.05, -0.4, 0.4), wall_y(-(HALF_WID + CLEAR + 0.03), -1.5, 1.5))))
    (vx, _, _), _ = lim(b, (0.4, 0, 0))
    assert vx == pytest.approx(0.4)
    (_, vy, _), _ = lim(b, (0, 0.2, 0))  # strafing into it is stopped
    assert vy == 0.0


def test_people_leave_no_ghosts():
    """An obstacle in the visible area that is no longer seen decays in DECAY_S, even with no
    floor evidence for its cells."""
    from go2hub.memgrid import DECAY_S

    person = wall_x(HALF_LEN + 0.6, -0.2, 0.2)
    b = brake_with(person, now=100.0)
    (vx, _, _), _ = lim(b, (0.5, 0, 0))
    assert vx < 0.2
    nothing = np.empty((0, 3))
    for k in range(1, 5):  # person walked off; later frames see no points there (no floor either)
        b.update(nothing, 100.0 + k * 0.8, P0, GROUND, 100.0 + k * 0.8)
    assert 100.0 + 4 * 0.8 - 100.0 > DECAY_S
    (vx, _, _), _ = lim(b, (0.5, 0, 0))
    assert vx == pytest.approx(0.5)


def test_occluded_behind_is_remembered():
    from go2hub.memgrid import DECAY_S

    box = wall_x(-(HALF_LEN + CLEAR + 0.3), -0.2, 0.2)  # low box behind, in the body's shadow
    b = brake_with(np.vstack((around(), box)), now=100.0)
    later = floor(0.4, 3, -3, 3)
    for k in range(1, 6):
        b.update(later, 100.0 + k * 2.0, P0, GROUND, 100.0 + k * 2.0)  # 10 s later, > DECAY_S
    (vx, _, _), info = lim(b, (-0.2, 0, 0))
    assert vx == 0.0 and info.dir == "back"


CAP = __import__("pathlib").Path(__file__).resolve().parents[1] / "captures" / "view-20261210-171537.cap"


@pytest.mark.skipif(not CAP.exists(), reason="live garage capture is local only (gitignored)")
def test_live_garage_capture():
    """Recorded live 2026-12-10 17:15 from the hub (viewcap, 30 s, a person driving the dog indoors).
    Forward commands keep full speed whenever the live scan shows >= 1.2 m free ahead; the dog
    is stopped where it really got within 0.06 m of something."""
    from go2hub import capfile, lidar

    recs = list(capfile.read(CAP))
    states = [(ts, o["data"]) for ts, k, o in recs if k == capfile.TOPIC and o["topic"] == "hub/state"]
    frames = [(ts, lidar.unpack_frame(o)[1].astype(float)) for ts, k, o in recs if k == capfile.HUBLIDAR]
    b = Brake()
    kept, stopped_close = [], []
    for ts, pts in frames:
        st = min(states, key=lambda s: abs(s[0] - ts))[1]
        P = st["pose"]
        g = P["z"] - st["body_height"]
        b.update(pts, ts, P, g, ts)
        c, s = math.cos(P["yaw"]), math.sin(P["yaw"])
        dx, dy = pts[:, 0] - P["x"], pts[:, 1] - P["y"]
        bx, by, h = c * dx + s * dy, -s * dx + c * dy, pts[:, 2] - g
        band = (h >= 0.08) & (h <= 0.5)
        fr = band & (bx > HALF_LEN) & (np.abs(by) < 0.3)
        live_front = (bx[fr] - HALF_LEN).min() if fr.any() else math.inf
        fp = band & (bx > HALF_LEN) & (np.abs(by) < HALF_WID + CLEAR)  # in the footprint's path
        path_front = (bx[fp] - HALF_LEN).min() if fp.any() else math.inf
        for cmd in ((0.5, 0, 0), (0.3, 0, 0), (0.2, 0, 0.1)):
            out = b.limit(*cmd)
            if live_front > 1.2:
                kept.append(out[0] / cmd[0])
            elif path_front < 0.3:
                stopped_close.append(out[0])
    kept = np.array(kept)
    assert (kept > 0.99).mean() > 0.97, (kept < 0.99).sum()
    assert stopped_close and max(stopped_close) == 0.0


def test_creeps_at_walking_speed_until_the_stop_distance():
    """heelbench 12-15: a 0.2 m/s nudge ramped to ~0.05 m/s near the bins; the Go2 does not step that slowly, so it
    stalled short of the stop distance. Between stop and full: at least CREEP_V; at the stop distance: 0."""
    from go2hub.brake import CREEP_V
    near = STOP_M + 0.15 * (FULL_M - STOP_M)  # ramp ~0.15 -> 0.03 m/s without the floor
    b = brake_with(np.vstack((around(), wall_x(HALF_LEN + CLEAR + near))))
    (vx, _, _), info = lim(b, (0.2, 0, 0))
    assert vx == pytest.approx(CREEP_V, abs=0.01) and info.active and not info.stopped
    b = brake_with(np.vstack((around(), wall_x(HALF_LEN + CLEAR + STOP_M * 0.5))))
    (vx, _, _), info = lim(b, (0.2, 0, 0))
    assert vx == 0.0
