"""Phone scan / alignment math (PROTOCOL.md "Phone scan, alignment, go-to"). Synthetic data only."""
import base64
import math

import numpy as np
import pytest

from go2hub import phonescan as ps


def rz(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


# ground truth: odom = Rz(YAW) P + T
YAW, T = math.radians(117.0), np.array([3.2, -1.7, 0.42])
GT = ps.Align4(x=T[0], y=T[1], z=T[2], yaw=YAW)


def tag_corners_ar(dog, size=0.12, noise=0.0, rng=None):
    """Where the phone would see the tag corners (AR) for a dog pose in odom."""
    centre, head = ps.tag_in_odom(dog)
    h = np.array([math.cos(head), math.sin(head), 0]) * size / 2
    r = np.array([math.sin(head), -math.cos(head), 0]) * size / 2  # right of HEAD, seen from above
    corners_odom = [centre + h - r, centre + h + r, centre - h + r, centre - h - r]  # TL TR BR BL
    c = GT.odom_to_ar(np.array(corners_odom))
    if noise and rng is not None:
        c = c + rng.normal(0, noise, c.shape)
    return c.tolist()


def test_frames_roundtrip():
    p = np.array([[1.0, 2.0, 3.0], [-4, 0.5, 0.1]])
    assert np.allclose(ps.ar_to_p(ps.p_to_ar(p)), p)
    o = GT.p_to_odom(p)
    assert np.allclose(GT.odom_to_p(o), p)
    ar = ps.p_to_ar(p)
    M = np.array(GT.m_odom_to_ar()).reshape(4, 4).T  # column-major on the wire
    got = (M @ np.c_[o, np.ones(len(o))].T).T[:, :3]
    assert np.allclose(got, ar, atol=1e-5)
    assert abs(np.linalg.det(np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]))) == 1


def test_tag_geometry_flat_and_head():
    dog = {"x": 1.0, "y": 2.0, "z": 0.3, "yaw": 0.6}
    centre, yaw_p, tilt = ps.tag_from_corners(tag_corners_ar(dog))
    assert tilt < 1.0
    assert abs(ps.wrap(yaw_p + YAW - dog["yaw"])) < 1e-6
    assert np.allclose(GT.p_to_odom(centre), ps.tag_in_odom(dog)[0], atol=1e-6)


def test_tag_upside_down_is_rejected():
    s = ps.PhoneScan()
    dog = {"x": 0.0, "y": 0.0, "z": 0.3, "yaw": 0.0}
    c = tag_corners_ar(dog)
    flipped = [c[1], c[0], c[3], c[2]]  # mirror: normal points down
    s.on_tag({"id": 0, "corners": flipped, "size_m": 0.12}, dog, True)
    assert s.tags == [] and "flat" in (s.reason or "")


def test_tag_auto_align_recovers_transform():
    rng = np.random.default_rng(1)
    now = [100.0]
    s = ps.PhoneScan(clock=lambda: now[0])
    dog = {"x": 2.5, "y": -0.8, "z": 0.31, "yaw": -2.4}
    trig = None
    for i in range(6):
        now[0] += 0.2
        trig = s.on_tag({"id": 0, "corners": tag_corners_ar(dog, noise=0.003, rng=rng), "size_m": 0.12}, dog, True)
    assert trig == "auto"
    assert s.solve_from_tags(require_still=True)
    a = s.align
    assert abs(ps.wrap(a.yaw - YAW)) < math.radians(2.0)
    assert np.allclose([a.x, a.y, a.z], T, atol=0.03)
    assert s.residual_m < 0.01
    m = s.align_msg()
    assert m["ok"] and m["method"] == "tag" and len(m["M"]) == 16
    # live residual: the dog walks 2 m, the phone keeps seeing the tag. One 12 cm tag at one spot: ~1 deg yaw,
    # so a few cm at 2 m.
    dog2 = {"x": 4.0, "y": 0.5, "z": 0.31, "yaw": 0.3}
    now[0] += 1
    s.on_tag({"id": 0, "corners": tag_corners_ar(dog2, noise=0.003, rng=rng), "size_m": 0.12}, dog2, False)
    assert s.live_residual() < 0.06
    # the dog stops at the new spot: the hub refines with both spots (yaw from the tag centres)
    trig = [s.on_tag({"id": 0, "corners": tag_corners_ar(dog2, noise=0.003, rng=rng), "size_m": 0.12}, dog2, True)
            for _ in range(4) if not now.__setitem__(0, now[0] + 0.2)]
    assert "refine" in trig
    yaw_err1 = abs(ps.wrap(a.yaw - YAW))
    assert s.solve_from_tags(require_still=True)
    assert len(s.spots) == 2
    assert abs(ps.wrap(s.align.yaw - YAW)) < max(yaw_err1, math.radians(0.3))
    # odom drifts 0.4 m: live residual shows it
    drift = dict(dog2, x=dog2["x"] + 0.4)
    for _ in range(5):
        now[0] += 0.2
        s.on_tag({"id": 0, "corners": tag_corners_ar(dog2), "size_m": 0.12}, drift, False)
    assert s.live_residual() > 0.3


def test_moving_dog_does_not_auto_align():
    s = ps.PhoneScan()
    dog = {"x": 0.0, "y": 0.0, "z": 0.3, "yaw": 0.0}
    for _ in range(8):
        assert s.on_tag({"id": 0, "corners": tag_corners_ar(dog), "size_m": 0.12}, dog, False) is None


def test_wrong_tag_id_ignored():
    s = ps.PhoneScan()
    dog = {"x": 0.0, "y": 0.0, "z": 0.3, "yaw": 0.0}
    s.on_tag({"id": 7, "corners": tag_corners_ar(dog)}, dog, True)
    assert s.tags == []


def backyard(rng, n=60000):
    """Fence 14 x 9 m, a shed, two trees, ground. World frame = odom here."""
    pts = []
    def wall(x0, y0, x1, y1, h, k):
        t = rng.random(k); z = rng.random(k) * h
        pts.append(np.c_[x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, z])
    wall(-4, -3, 10, -3, 1.8, 6000); wall(10, -3, 10, 6, 1.8, 4000); wall(10, 6, -4, 6, 1.8, 6000)
    wall(-4, 6, -4, -3, 1.8, 4000)
    for (x0, y0, x1, y1) in [(6, 3, 8.5, 3), (8.5, 3, 8.5, 5), (8.5, 5, 6, 5), (6, 5, 6, 3)]:
        wall(x0, y0, x1, y1, 2.2, 1500)
    for cx, cy in [(1.0, 1.5), (4.0, -1.0)]:
        a = rng.random(1500) * 2 * math.pi
        pts.append(np.c_[cx + 0.15 * np.cos(a), cy + 0.15 * np.sin(a), rng.random(1500) * 3])
    g = rng.random((n, 2)) * [14, 9] + [-4, -3]
    pts.append(np.c_[g, rng.normal(0, 0.01, n)])
    return np.concatenate(pts)


@pytest.mark.parametrize("dog_xy", [(8.0, 1.5), (3.0, -1.0)])
def test_icp_global_recovers_transform(dog_xy):
    rng = np.random.default_rng(2)
    world = backyard(rng)
    ground = 0.0
    dog = np.array([dog_xy[0], dog_xy[1]])
    # dog voxel map: 6.4 m window around the dog, 5 cm voxels (odom = world)
    win = world[np.all(np.abs(world[:, :2] - dog) < 3.2, axis=1)]
    dog_map = ps.voxel_down(win, 0.05)
    # phone scan: the whole yard, seen from P, with noise
    phone_p = GT.odom_to_p(world) + rng.normal(0, 0.01, world.shape)
    r = ps.solve_icp(phone_p, dog_map, ground)
    assert r["ok"], r
    a = r["align"]
    assert abs(ps.wrap(a.yaw - YAW)) < math.radians(2.0), math.degrees(a.yaw)
    assert np.allclose([a.x, a.y], T[:2], atol=0.08)
    assert abs(a.z - T[2]) < 0.06


def test_icp_open_ground_refuses():
    rng = np.random.default_rng(3)
    g = rng.random((20000, 2)) * 20
    world = np.c_[g, rng.normal(0, 0.01, len(g))]
    r = ps.solve_icp(GT.odom_to_p(world), ps.voxel_down(world[np.all(np.abs(world[:, :2] - 10) < 3.2, axis=1)], 0.05), 0.0)
    assert not r["ok"] and "tag" in r["reason"]


def test_scan_chunks_dedupe_and_reset():
    s = ps.PhoneScan()
    pts = np.array([[0, 0, 0], [0.01, 0.0, 0.0], [1, 1, 1]], dtype="<f4")
    msg = {"t": "phone_scan", "seq": 1, "n": 3, "enc": "f32-b64", "data": base64.b64encode(pts.tobytes()).decode()}
    assert s.on_scan(msg) == 2  # first two share a 5 cm voxel
    assert s.on_scan(msg) == 0
    assert s.scan_n == 2 and s.scan_cloud().shape == (2, 3)
    assert s.on_scan({"n": 2, "enc": "f32-b64", "data": base64.b64encode(pts.tobytes()).decode()}) == 0  # size mismatch
    s.on_scan({"reset": True})
    assert s.scan_n == 0


def test_come_to_me_goal():
    g = ps.come_to_me_goal((5.0, 0.0), (0.0, 0.0), 1.0)
    assert g == pytest.approx((4.0, 0.0))
    assert ps.come_to_me_goal((1.1, 0.0), (0.0, 0.0), 1.0) is None
