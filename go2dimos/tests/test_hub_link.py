"""HubLink against the hub (replay) + parse helpers. Run: .venv-cam/bin/python -m pytest go2dimos/tests"""
import json
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
from go2dimos.hub_link import HubLink, parse_lidar, split_mjpeg, wait_for  # noqa: E402

_CAP_DIR = Path(tempfile.mkdtemp(prefix="go2fakecap-"))
CAP = str(_CAP_DIR / "fake.cap")  # synthetic capture (go2hub.fakecap), made on first use


def test_parse_lidar_roundtrip():
    import struct
    pts = np.array([[1.0, -2.5, 0.25], [0.0, 0.0, 0.0]], dtype="<f2")
    frame = struct.pack("<8sId", b"GO2LIDR1", 2, 12.5) + pts.tobytes()
    ts, out = parse_lidar(frame)
    assert ts == 12.5 and out.shape == (2, 3) and out[0, 1] == pytest.approx(-2.5)


def test_split_mjpeg_keeps_partial_tail():
    buf = bytearray(b"--go2frame\r\n\r\n\xff\xd8AA\xff\xd9\r\n--go2frame\r\n\r\n\xff\xd8BB")
    assert split_mjpeg(buf) == [b"\xff\xd8AA\xff\xd9"]
    buf += b"\xff\xd9"
    assert split_mjpeg(buf) == [b"\xff\xd8BB\xff\xd9"]


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture()
def shim():
    if not Path(CAP).exists():
        from go2hub import fakecap
        fakecap.write(CAP, seconds=20)
    port = _free_port()
    p = subprocess.Popen([sys.executable, "-m", "go2hub", "--replay", CAP, "--port", str(port),
                          "--host", "127.0.0.1", "--no-bonjour", "--dimos", "none"], cwd=HERE,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", port), 0.1).close()
                break
            except OSError:
                time.sleep(0.1)
        yield f"http://127.0.0.1:{port}"
    finally:
        p.terminate()
        p.wait(5)


def test_link_gets_state_lidar_video_and_goal(shim):
    link = HubLink(shim, dry_run=True)
    got = {"lidar": 0, "jpeg": 0, "msgs": []}
    link.on_lidar = lambda ts, pts: got.__setitem__("lidar", got["lidar"] + 1)
    link.on_jpeg = lambda j: got.__setitem__("jpeg", got["jpeg"] + 1)
    link.on_msg = lambda d: got["msgs"].append(d)
    link.start()
    try:
        assert wait_for(lambda: link.state is not None and got["lidar"] > 0 and got["jpeg"] > 0, 8)
        assert link.role == "planner"
        # a pilot sends a goal; the planner (us) receives it
        import aiohttp, asyncio

        async def pilot():
            async with aiohttp.ClientSession() as s, s.ws_connect(shim.replace("http", "ws") + "/ws") as ws:
                await ws.send_str(json.dumps({"t": "hello", "name": "phone", "role": "pilot"}))
                await ws.send_str(json.dumps({"t": "goal", "x": 1.5, "y": -0.5}))
                await asyncio.sleep(0.5)
        asyncio.run(pilot())
        assert wait_for(lambda: any(m.get("t") == "goal" for m in got["msgs"]), 3)
        g = next(m for m in got["msgs"] if m.get("t") == "goal")
        assert (g["x"], g["y"], g["from"]) == (1.5, -0.5, "phone")
        # dry run never sends a move
        assert link.move(0.3, 0, 0) is False and link.dropped_moves == 1 and link.sent_moves == 0
    finally:
        link.stop()


def test_goal_from_controller_hands_control_to_planner(shim):
    """Control rules v2 (R2): in Drive a goal moves control to DimOS in the same step (no planner take_control);
    in Plan only it does not; a pilot's take_control takes it back."""
    import aiohttp, asyncio
    link = HubLink(shim, dry_run=True, video=False)
    link.start()
    try:
        assert wait_for(lambda: link.state is not None and link.role == "planner", 5)

        async def pilot():
            async with aiohttp.ClientSession() as s, s.ws_connect(shim.replace("http", "ws") + "/ws") as ws:
                await ws.send_str(json.dumps({"t": "hello", "name": "phone", "role": "pilot"}))
                await ws.send_str(json.dumps({"t": "take_control"}))
                link.send({"t": "dimos", "status": "idle", "dry_run": True, "planner_dry_run": True})
                await asyncio.sleep(0.3)
                await ws.send_str(json.dumps({"t": "goal", "x": 1.0, "y": 0.0}))  # Plan only: no hand-over
                await asyncio.sleep(0.3)
                before = link.state["controller"]
                link.send({"t": "dimos", "status": "idle", "dry_run": False, "planner_dry_run": False})  # Drive
                await asyncio.sleep(0.2)
                await ws.send_str(json.dumps({"t": "goal", "x": 1.0, "y": 0.0}))
                await asyncio.sleep(0.3)
                during = link.state["controller"]
                await ws.send_str(json.dumps({"t": "take_control"}))
                await asyncio.sleep(0.3)
                return before, during, link.state["controller"]
        assert asyncio.run(pilot()) == ("phone", "DimOS", "phone")
    finally:
        link.stop()


def test_shape_twist_raises_slow_turn_in_place():
    """Real dog 2026-12-11: DimOS's initial_rotation asked 0.2-0.3 rad/s, the Go2 twitched and never turned."""
    from go2dimos.hub_link import shape_twist
    assert shape_twist(0.0, 0.0, 0.2, 0.5) == (0.0, 0.0, 0.5)
    assert shape_twist(0.0, 0.0, -0.2, 0.5) == (0.0, 0.0, -0.5)
    assert shape_twist(0.01, 0.0, 0.3, 0.5) == (0.01, 0.0, 0.5)  # still "in place"
    assert shape_twist(0.0, 0.0, 0.55, 0.5) == (0.0, 0.0, 0.55)  # already above: unchanged
    assert shape_twist(0.0, 0.0, 0.0, 0.5) == (0.0, 0.0, 0.0)  # stop stays a stop
    assert shape_twist(0.3, 0.0, 0.1, 0.5) == (0.3, 0.0, 0.1)  # walking: heading trim untouched


def test_planner_turn_reaches_dog_boosted(shim):
    """End to end on the replay hub: phone holds control, DimOS in Drive, the phone's goal hands control to DimOS in
    one step (v2 R2) and its 0.2 rad/s turn goes out as MIN_TURN_WZ."""
    import aiohttp, asyncio
    from go2dimos.hub_link import MIN_TURN_WZ
    link = HubLink(shim, dry_run=False, video=False)
    link.start()
    try:
        assert wait_for(lambda: link.state is not None and link.role == "planner", 5)

        async def pilot():
            async with aiohttp.ClientSession() as s, s.ws_connect(shim.replace("http", "ws") + "/ws") as ws:
                await ws.send_str(json.dumps({"t": "hello", "name": "phone", "role": "pilot"}))
                await ws.send_str(json.dumps({"t": "take_control"}))
                link.send({"t": "dimos", "status": "idle", "dry_run": False, "planner_dry_run": False})
                await asyncio.sleep(0.3)
                await ws.send_str(json.dumps({"t": "goal", "x": 0.0, "y": 1.2}))
                await asyncio.sleep(0.4)
        asyncio.run(pilot())
        assert link.state["controller"] == "DimOS"
        assert link.move(0.0, 0.0, 0.2) is True
        assert link.last_move == ((0.0, 0.0, 0.2), (0.0, 0.0, MIN_TURN_WZ)) and link.boosted_moves == 1
    finally:
        link.stop()
