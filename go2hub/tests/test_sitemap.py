"""Merged site map (PROTOCOL.md "Merged site map"): live carving, layers, save/load, relocalization by ICP and by tag
(phone in the saved AR world) over a real WS. Synthetic data only."""
import asyncio
import math

import aiohttp
import numpy as np
import pytest

from go2hub import sitemap as sm
from go2hub.phonescan import Align4, ar_to_p, p_to_ar, tag_in_odom, voxel_down, wrap
from go2hub.sitemap import SiteMap, compose, inverse
from go2hub.tests.test_phonescan import backyard
from go2hub.tests.test_planner import _close, _connect, _hub, cap  # noqa: F401


def box(x, y, w=0.4, h=0.4, top=0.6):
    xx, yy, zz = np.mgrid[x - w / 2:x + w / 2:0.05, y - h / 2:y + h / 2:0.05, 0.05:top:0.05]
    return np.c_[xx.ravel(), yy.ravel(), zz.ravel()]


def floor(x0, x1, y0, y1):
    g = np.mgrid[x0:x1:0.05, y0:y1:0.05].reshape(2, -1).T + 0.025
    return np.c_[g, np.zeros(len(g))]


def test_compose_inverse():
    a = Align4(x=1.0, y=-2.0, z=0.3, yaw=0.7)
    b = Align4(x=-0.5, y=0.4, z=-0.1, yaw=-2.0)
    p = np.array([[0.3, 0.2, 0.1], [4.0, -1.0, 0.5]])
    assert np.allclose(compose(a, b).p_to_odom(p), a.p_to_odom(b.p_to_odom(p)))
    assert np.allclose(inverse(a).p_to_odom(a.p_to_odom(p)), p)


def test_live_wins_new_obstacle_and_removal():
    m = SiteMap()
    # phone base: floor + a box at (2, 0) that is gone by now, and a wall far away the dog never sees
    m.add_base(np.concatenate([floor(-1, 4, -1, 1), box(2.0, 0.0), box(8.0, 0.0)]))
    # the dog sees the area around (2, 0): floor only (box removed), and a NEW box at (1, 0.5)
    m.add_live(np.concatenate([floor(0, 3, -1, 1)[~((np.abs(floor(0, 3, -1, 1)[:, 0] - 1) < 0.2) &
                                                     (np.abs(floor(0, 3, -1, 1)[:, 1] - 0.5) < 0.2))],
                               box(1.0, 0.5)]))
    pts = sm.pts_of(m.merged())
    high = pts[pts[:, 2] > 0.1]
    near = lambda x, y: np.any((np.abs(high[:, 0] - x) < 0.15) & (np.abs(high[:, 1] - y) < 0.15))  # noqa: E731
    assert not near(2.0, 0.0)  # removed obstacle: cleared by the first frame that saw its columns
    assert near(1.0, 0.5)  # new obstacle: in at once
    assert near(8.0, 0.0)  # never seen by the dog: the phone base stays
    # a later frame without the new box clears it again
    m.add_live(floor(0, 3, -1, 1))
    high = sm.pts_of(m.merged())
    high = high[high[:, 2] > 0.1]
    assert not np.any((np.abs(high[:, 0] - 1.0) < 0.15) & (np.abs(high[:, 1] - 0.5) < 0.15))


def test_planner_prior_excludes_seen_columns_and_dog():
    m = SiteMap()
    m.add_base(np.concatenate([box(2.0, 0.0), box(6.0, 0.0), box(0.3, 0.0)]))
    m.add_live(floor(1.5, 2.5, -0.5, 0.5))  # dog saw the (2, 0) columns
    o = m.prior_for_planner((0.0, 0.0))
    assert o is not None
    assert not np.any(np.abs(o[:, 0] - 2.0) < 0.15)  # seen this session: DimOS has it from the live frames
    assert np.any(np.abs(o[:, 0] - 6.0) < 0.15)
    assert not np.any(np.hypot(o[:, 0], o[:, 1]) < 0.8)  # the dog's own spot
    full = m.prior_for_planner((0.0, 0.0), exclude_live=False)  # planner (re)connect: everything
    assert len(full) > len(o)


def test_not_localized_merges_nothing():
    m = SiteMap()
    m.m_from_odom = None
    assert m.add_live(box(1, 1)) == 0 and len(m.live) == 0


def test_save_load_roundtrip(tmp_path):
    m = SiteMap()
    m.add_base(box(3.0, 1.0))
    m.add_live(np.concatenate([floor(0, 2, 0, 2), box(1.0, 1.0)]))
    mp = Align4(x=1.0, y=2.0, z=0.1, yaw=0.5)
    m.save("yard", mp, maps_dir=tmp_path)
    assert (tmp_path / "yard.npz").exists() and (tmp_path / "yard.json").exists()
    m2 = SiteMap.load("yard", maps_dir=tmp_path)
    assert m2.m_from_odom is None  # new session: must relocalize
    assert m2.m_from_phone_saved == mp
    assert len(m2.past) == len(m.live) and len(m2.base) == len(m.base)
    assert np.array_equal(m2.merged(), m.merged())
    assert SiteMap.listing(tmp_path)[0]["name"] == "yard"
    with pytest.raises(ValueError):
        m.save("../etc/x", None, maps_dir=tmp_path)


def _dog_window(world, xy, half=3.2):
    return voxel_down(world[np.all(np.abs(world[:, :2] - np.asarray(xy)) < half, axis=1)], 0.05)


def test_relocalize_icp_next_session():
    """Session 1: the dog maps the yard near the shed (M = odom1). Session 2: the dog restarted (odom2 is a
    different frame) somewhere else in the mapped area: ICP of its first frame against the stored map."""
    rng = np.random.default_rng(5)
    world = backyard(rng)  # world == odom1 == M
    m = SiteMap()
    for xy in [(7.0, 1.5), (5.0, 0.5), (3.0, -1.0), (8.0, 4.0)]:
        m.add_live(_dog_window(world, xy))
    m2 = SiteMap()
    m2.past, m2.m_from_odom = m.live, None
    truth = Align4(x=2.7, y=-0.4, z=0.0, yaw=math.radians(-48))  # M <- odom2
    frame_odom2 = inverse(truth).p_to_odom(_dog_window(world, (6.5, 2.0)))
    r = m2.relocalize_icp(frame_odom2, 0.0)
    assert r["ok"], r
    got = r["m_from_odom"]
    assert abs(wrap(got.yaw - truth.yaw)) < math.radians(2)
    assert math.hypot(got.x - truth.x, got.y - truth.y) < 0.08


def _corners(dog, phone_to_odom: Align4, size=0.12):
    centre, head = tag_in_odom(dog)
    h = np.array([math.cos(head), math.sin(head), 0]) * size / 2
    r = np.array([math.sin(head), -math.cos(head), 0]) * size / 2
    c = np.array([centre + h - r, centre + h + r, centre - h + r, centre - h - r])
    return p_to_ar(inverse(phone_to_odom).p_to_odom(c)).tolist()


def test_tag_relocalization_next_session_over_ws(cap, tmp_path, monkeypatch):  # noqa: F811
    """Session 1 saves a map while the phone is tag-aligned (stores T_M_P). Session 2: new hub, the dog's odom
    is a different frame; the phone reloads the saved AR world (phone_world) and sees the tag -> the hub
    places the dog in M = T_M_P * inv(T_odom2_P)."""
    monkeypatch.setattr(sm, "MAPS_DIR", tmp_path)
    A1 = Align4(x=1.2, y=-0.6, z=0.3, yaw=0.8)  # session 1: odom1 <- P (M = odom1)
    A2 = Align4(x=-3.0, y=2.0, z=0.1, yaw=-1.9)  # session 2: odom2 <- P (same AR world, new dog odom)

    async def session(A, steps):
        hub, srv, task = await _hub(cap)
        hub._dog_still = lambda: True
        out = None
        async with aiohttp.ClientSession() as http:
            scan = await _connect(http, srv, "phone scan", "viewer", lite=True)
            await asyncio.sleep(0.6)
            out = await steps(hub, scan, A)
            await _close(hub, srv, task, scan)
        return out

    async def tags(hub, scan, A, n=6):
        for _ in range(n):
            pose, _ = hub.current_pose()
            await scan.send(t="phone_tag", id=0, size_m=0.12, corners=_corners(pose, A), ts=0)
            await asyncio.sleep(0.12)

    async def s1(hub, scan, A):
        await tags(hub, scan, A)
        assert hub.phone.align is not None
        await scan.send(t="map_save", name="yard")
        await asyncio.sleep(0.3)
        res = [m for m in scan.of("map_result") if m["op"] == "save"]
        assert res and res[-1]["ok"], scan.of("map_result")
        return hub.map.m_from_phone_saved

    async def s2(hub, scan, A):
        await scan.send(t="map_load", name="yard")
        await asyncio.sleep(0.3)
        st = scan.of("map_status")[-1]
        assert st["name"] == "yard" and st["localized"] is False and st["has_phone_frame"]
        await scan.send(t="phone_world", map="yard", relocalized=True)
        await tags(hub, scan, A)
        await asyncio.sleep(0.5)
        return [m for m in scan.of("map_status") if m["localized"]], scan.last_state()["map"]

    mp = asyncio.run(session(A1, s1))
    # M = odom1, so T_M_P = A1. 2 mrad (0.11 deg): after other tests the replay dog sits elsewhere at the sighting and
    # the solve lands at 1.05 mrad (seen on main 12-11, order-dependent); 1 mrad was tighter than the tag solve.
    assert mp is not None and abs(wrap(mp.yaw - A1.yaw)) < 2e-3
    loc, summary = asyncio.run(session(A2, s2))
    assert loc, "never localized"
    T = loc[-1]["T_M_odom"]
    truth = compose(A1, inverse(A2))
    assert abs(wrap(T["yaw"] - truth.yaw)) < math.radians(1)
    assert math.hypot(T["x"] - truth.x, T["y"] - truth.y) < 0.03
    assert loc[-1]["method"].startswith("tag") and summary["localized"]
