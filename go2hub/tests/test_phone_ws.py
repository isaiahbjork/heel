"""Phone scan socket end to end over a real WS on the replay fake dog: lite hello, synthetic phone poses and tag
sightings -> auto alignment -> phone_align; phone-frame tap goal and come-to-me reach the planner as odom goals."""
import asyncio
import base64
import math

import aiohttp
import numpy as np
import pytest

from go2hub import phonescan as ps
from go2hub.tests.test_phonescan import GT, tag_corners_ar
from go2hub.tests.test_planner import _close, _connect, _hub, cap  # noqa: F401 (fixture)


def test_phone_align_and_goals(cap):  # noqa: F811
    async def go():
        hub, srv, task = await _hub(cap)
        async with aiohttp.ClientSession() as http:
            dimos = await _connect(http, srv, "DimOS", "planner")
            pilot = await _connect(http, srv, "phone", "pilot")
            scan = await _connect(http, srv, "phone scan", "viewer", lite=True)
            await asyncio.sleep(0.6)
            assert hub.link_ok()
            assert scan.frames == [] and not scan.of("grid")  # lite: no LiDAR, no grid
            assert scan.of("state")  # state still comes

            # not aligned yet: a phone tap goal is refused
            await pilot.send(t="goal", x=1.0, y=0.0, z=-2.0, frame="phone")
            await asyncio.sleep(0.2)
            assert pilot.of("goal_result")[-1] == {"t": "goal_result", "ok": False, "x": None, "y": None, "id": None,
                                                   "reason": "not aligned"}

            # the fake capture's dog walks (0.1 m/s): no auto alignment, a manual one says so
            for _ in range(4):
                pose, _ = hub.current_pose()
                await scan.send(t="phone_tag", id=0, size_m=0.12, corners=tag_corners_ar(pose), ts=0)
                await asyncio.sleep(0.15)
            assert not [m for m in scan.of("phone_align") if m["ok"]]
            await scan.send(t="align", method="tag")
            await asyncio.sleep(0.2)
            assert "moving" in scan.of("phone_align")[-1]["reason"]
            await scan.send(t="align_reset")

            # the phone sees the tag on a still dog for ~1 s -> auto alignment
            hub._dog_still = lambda: True
            for _ in range(7):
                pose, _ = hub.current_pose()
                await scan.send(t="phone_tag", id=0, size_m=0.12, corners=tag_corners_ar(pose), ts=0)
                await asyncio.sleep(0.15)
            await asyncio.sleep(0.2)
            al = [m for m in scan.of("phone_align") if m["ok"]]
            assert al, scan.of("phone_align")
            a = al[-1]
            assert a["method"] == "tag" and a["residual_m"] < 0.01
            assert abs(ps.wrap(a["T"]["yaw"] - GT.yaw)) < math.radians(0.5)
            assert pilot.of("phone_align")  # a change goes to every client

            # phone pose stream + scan chunk
            phone_odom = np.array([pose["x"] + 3.0, pose["y"] + 1.0, 1.4])
            p_ar = GT.odom_to_ar(phone_odom)
            await scan.send(t="phone_pose", ts=0, p=p_ar.tolist(), q=[0, 0, 0, 1], tracking="normal")
            pts = np.random.default_rng(0).random((500, 3)).astype("<f4")
            await scan.send(t="phone_scan", seq=1, n=500, enc="f32-b64", data=base64.b64encode(pts.tobytes()).decode())
            await asyncio.sleep(0.3)
            ph = scan.last_state()["phone"]
            assert ph["aligned"] and ph["method"] == "tag" and ph["scan_points"] > 100

            # tap goal in AR -> odom goal at the planner
            target = np.array([pose["x"] + 2.0, pose["y"] - 1.5, 0.0])
            t_ar = GT.odom_to_ar(target)
            await pilot.send(t="goal", x=float(t_ar[0]), y=float(t_ar[1]), z=float(t_ar[2]), frame="phone")
            await asyncio.sleep(0.2)
            g = dimos.of("goal")[-1]
            assert g["x"] == pytest.approx(target[0], abs=0.02) and g["y"] == pytest.approx(target[1], abs=0.02)
            gr = pilot.of("goal_result")[-1]
            assert gr["ok"] and gr["id"] == g["id"]

            # come to me: 1 m short of the phone, on the dog-phone line
            await pilot.send(t="come_to_me")
            await asyncio.sleep(0.2)
            g = dimos.of("goal")[-1]
            d = np.hypot(phone_odom[0] - g["x"], phone_odom[1] - g["y"])
            assert d == pytest.approx(1.0, abs=0.03)
            assert pilot.of("goal_result")[-1]["ok"]

            # a viewer (the scan socket) cannot send goals
            await scan.send(t="come_to_me")
            await asyncio.sleep(0.2)
            assert scan.of("goal_result")[-1]["reason"] == "not allowed"

            # reset
            await scan.send(t="align_reset")
            await asyncio.sleep(0.2)
            assert scan.of("phone_align")[-1]["ok"] is False
            await _close(hub, srv, task, dimos, pilot, scan)

    asyncio.run(go())


def test_icp_align_over_ws_refuses_without_structure(cap):  # noqa: F811
    """The fake capture's map is a ring + rotating wall; a random phone scan must not 'align' to it."""
    async def go():
        hub, srv, task = await _hub(cap)
        async with aiohttp.ClientSession() as http:
            scan = await _connect(http, srv, "phone scan", "viewer", lite=True)
            await asyncio.sleep(0.6)
            pts = (np.random.default_rng(1).random((2000, 3)) * [10, 0.02, 10]).astype("<f4")  # flat ground only
            await scan.send(t="phone_scan", seq=1, n=2000, enc="f32-b64", data=base64.b64encode(pts.tobytes()).decode())
            await scan.send(t="align", method="icp")
            for _ in range(40):
                await asyncio.sleep(0.1)
                if scan.of("phone_align"):
                    break
            m = scan.of("phone_align")[-1]
            assert m["ok"] is False and m["reason"]
            await _close(hub, srv, task, scan)

    asyncio.run(go())


def test_prior_frame_to_planner_live_columns_win(cap, monkeypatch):  # noqa: F811
    """The aligned phone scan reaches the planner as an extra LiDAR frame; any column the dog's LiDAR has
    returned from is left out (DimOS carves per column, so live data is never overwritten by the prior)."""
    from go2hub import server

    monkeypatch.setattr(server, "MAP_CHECK_S", 0.3)

    async def go():
        hub, srv, task = await _hub(cap)
        async with aiohttp.ClientSession() as http:
            dimos = await _connect(http, srv, "DimOS", "planner", lidar="full")
            scan = await _connect(http, srv, "phone scan", "viewer", lite=True)
            await asyncio.sleep(0.8)
            assert len(hub.map.live_cols) > 100  # every frame goes into the merged map's live layer
            hub._dog_still = lambda: True
            for _ in range(6):
                pose, _ = hub.current_pose()
                await scan.send(t="phone_tag", id=0, size_m=0.12, corners=tag_corners_ar(pose), ts=0)
                await asyncio.sleep(0.12)
            assert hub.phone.align is not None
            live = np.asarray(hub.pts, dtype=np.float64)
            far = np.array([[pose["x"] + 12.0, pose["y"] + 5.0, 0.4]])  # far outside the dog's map
            ghost = live[len(live) // 2:len(live) // 2 + 1].copy()  # a column the dog sees
            ghost[0, 2] += 0.3
            odom = np.concatenate([far, ghost])
            ar = GT.odom_to_ar(odom).astype("<f4")
            await scan.send(t="phone_scan", seq=1, n=len(ar), enc="f32-b64", data=base64.b64encode(ar.tobytes()).decode())
            await asyncio.sleep(1.2)
            assert len(hub.map.live_cols) > 100
            prior = [p for _, p in dimos.frames if len(p) and np.any(np.abs(p[:, 0] - far[0, 0]) < 0.05)]
            assert prior, "no prior frame reached the planner"
            p = prior[-1].astype(np.float64)
            assert len(p) == 1 and np.allclose(p[0], far[0], atol=0.04)  # 5 cm voxel centre  # the ghost in a live column is gone
            assert scan.last_state()["phone"]["prior_points"] == 1
            assert not scan.frames  # the phone's lite socket never gets it
            await _close(hub, srv, task, dimos, scan)

    asyncio.run(go())
