"""Build the lightweight Go2 model (GLB + per-body OBJ + rig.json) from MuJoCo Menagerie.

Source: mujoco_menagerie/unitree_go2 (MuJoCo Menagerie unitree_go2, BSD-3-Clause, Unitree).
Run (tool venv is gitignored, rebuild with: uv venv models/.venv && uv pip install --python
models/.venv/bin/python trimesh pymeshlab numpy scipy networkx rtree):

    models/.venv/bin/python models/build_go2.py <path to mujoco_menagerie/unitree_go2>

Writes models/go2/{go2.glb, <body>.obj, go2.mtl, rig.json, LICENSE-go2-model.txt}.
"""
import json
import shutil
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pymeshlab
import trimesh
from scipy.spatial.transform import Rotation as R

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "unitree_go2")  # a mujoco_menagerie/unitree_go2 checkout
OUT = Path(__file__).resolve().parent / "go2"
# fraction of source triangles kept per mesh (leg meshes repeat 4x, hips are small on screen)
RATIO = {"base": 0.12, "hip": 0.05, "thigh": 0.08, "calf": 0.10, "foot": 0.05}
SMOOTH_DEG = 35.0  # normals split above this crease angle

LEGS = ["FL", "FR", "RL", "RR"]
BODIES = ["base"] + [f"{l}_{p}" for l in LEGS for p in ("hip", "thigh", "calf")]
# Unitree LowState motor order (FR first); see rig.json "joint_order_source".
JOINT_ORDER = [f"{l}_{p}" for l in ("FR", "FL", "RR", "RL") for p in ("hip", "thigh", "calf")]


def srgb_to_lin(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def fvec(s, n, default):
    return [float(x) for x in s.split()] if s else list(default)


def parse():
    root = ET.parse(SRC / "go2.xml").getroot()
    mats = {m.get("name"): fvec(m.get("rgba"), 4, (1, 1, 1, 1)) for m in root.iter("material")}
    bodies = []

    def walk(el, parent):
        name = el.get("name")
        j = el.find("joint")
        cls = j.get("class") if j is not None else None
        axis = None
        if j is not None:
            axis = fvec(j.get("axis"), 3, (1, 0, 0) if cls == "abduction" else (0, 1, 0))
        geoms = []
        for g in el.findall("geom"):
            if g.get("class") != "visual" or not g.get("mesh"):
                continue
            geoms.append(dict(mesh=g.get("mesh"), mat=g.get("material"),
                              pos=fvec(g.get("pos"), 3, (0, 0, 0)),
                              quat=fvec(g.get("quat"), 4, (1, 0, 0, 0))))
        bodies.append(dict(name=name, parent=parent,
                           pos=[0.0, 0.0, 0.0] if parent is None else fvec(el.get("pos"), 3, (0, 0, 0)),
                           quat=fvec(el.get("quat"), 4, (1, 0, 0, 0)),
                           joint=j.get("name") if j is not None else None, axis=axis,
                           range=fvec(j.get("range"), 2, ()) if j is not None and j.get("range") else None,
                           cls=cls, geoms=geoms))
        for c in el.findall("body"):
            walk(c, name)

    walk(root.find("worldbody").find("body"), None)
    # joint ranges come from default classes
    ranges = {"abduction": [-1.0472, 1.0472], "front_hip": [-1.5708, 3.4907],
              "back_hip": [-0.5236, 4.5379], "knee": [-2.7227, -0.83776]}
    for b in bodies:
        if b["joint"] and not b["range"]:
            b["range"] = ranges.get(b["cls"])
    key = root.find("keyframe/key[@name='home']")
    home = fvec(key.get("ctrl"), 12, ()) if key is not None else None
    return mats, bodies, home


_cache = {}


def load_mesh(name, ratio):
    if (name, ratio) in _cache:
        return _cache[(name, ratio)]
    m = trimesh.load(SRC / "assets" / f"{name}.obj", force="mesh", process=True)
    v, f = np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)
    n0 = len(f)
    target = max(120, int(n0 * ratio))
    # MeshLab quadric edge collapse: keeps the open CAD shells' boundaries and normals (a plain quadric
    # decimator tore the body shell into slivers at these ratios)
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(v, f))
    ms.meshing_merge_close_vertices(threshold=pymeshlab.PercentageValue(0.01))
    ms.meshing_decimation_quadric_edge_collapse(targetfacenum=target, preserveboundary=True, boundaryweight=2.0,
                                                preservenormal=True, preservetopology=True, optimalplacement=True,
                                                planarquadric=True, qualitythr=0.6, autoclean=True)
    out = ms.current_mesh()
    mm = trimesh.Trimesh(out.vertex_matrix(), out.face_matrix(), process=True)
    # Winding from the source: a face whose normal opposes the closest source face is flipped back
    # (collapses fold a few % of faces over; those render black/holed in SceneKit single-sided).
    # No fix_normals: on open CAD shells its global orientation guess flips whole patches.
    src = trimesh.Trimesh(v, f, process=False)
    _, _, fid = trimesh.proximity.closest_point(src, mm.triangles_center)
    bad = (mm.face_normals * src.face_normals[fid]).sum(1) < 0
    if bad.any():
        F = mm.faces.copy()
        F[bad] = F[bad][:, ::-1]
        mm = trimesh.Trimesh(mm.vertices, F, process=False)
    mm.remove_unreferenced_vertices()
    _cache[(name, ratio)] = (mm, n0)
    return mm, n0


def geom_mesh(g, ratio):
    mm, n0 = load_mesh(g["mesh"], ratio)
    mm = mm.copy()
    w, x, y, z = g["quat"]
    T = np.eye(4)
    T[:3, :3] = R.from_quat([x, y, z, w]).as_matrix()
    T[:3, 3] = g["pos"]
    mm.apply_transform(T)
    sm = trimesh.graph.smooth_shade(mm, angle=np.radians(SMOOTH_DEG))
    return sm, n0


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    mats, bodies, home = parse()
    mat_names = sorted(mats)
    # ---- per-body merged primitives grouped by material
    prims = {}  # body -> list of (mat, V, N, F)
    tri_src = tri_out = 0
    for b in bodies:
        groups = {}
        for g in b["geoms"]:
            sm, n0 = geom_mesh(g, RATIO[g["mesh"].split("_")[0]])
            tri_src += n0
            groups.setdefault(g["mat"], []).append(sm)
        prims[b["name"]] = []
        for mat, ms in groups.items():
            m = trimesh.util.concatenate(ms) if len(ms) > 1 else ms[0]
            prims[b["name"]].append((mat, np.asarray(m.vertices, np.float32),
                                     np.asarray(m.vertex_normals, np.float32),
                                     np.asarray(m.faces, np.uint32)))
            tri_out += len(m.faces)

    # ---- GLB
    buf = bytearray()
    views, accs, meshes, nodes = [], [], [], []

    def add_view(data, target):
        while len(buf) % 4:
            buf.append(0)
        off = len(buf)
        buf.extend(data)
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(data), "target": target})
        return len(views) - 1

    def add_acc(arr, ctype, typ, target, minmax=False):
        a = {"bufferView": add_view(arr.tobytes(), target), "componentType": ctype,
             "count": int(arr.shape[0] if arr.ndim > 1 else arr.size), "type": typ}
        if minmax:
            a["min"] = arr.min(0).tolist()
            a["max"] = arr.max(0).tolist()
        accs.append(a)
        return len(accs) - 1

    gl_mats = []
    for mn in mat_names:
        rgba = mats[mn]
        col = srgb_to_lin(rgba[:3]).tolist()
        if mn == "black":
            col = [0.018, 0.018, 0.02]  # pure 0 renders as a flat hole; Go2 shell is near-black
        gl_mats.append({"name": mn, "pbrMetallicRoughness": {
            "baseColorFactor": col + [rgba[3]],
            "metallicFactor": 0.35 if mn == "metal" else 0.05,
            "roughnessFactor": 0.45 if mn in ("metal", "white") else 0.6}})
    for b in bodies:
        ps = []
        for mat, V, N, F in prims[b["name"]]:
            idx = F.reshape(-1)
            if V.shape[0] < 65536:
                ia = add_acc(idx.astype(np.uint16), 5123, "SCALAR", 34963)
            else:
                ia = add_acc(idx, 5125, "SCALAR", 34963)
            ps.append({"attributes": {"POSITION": add_acc(V, 5126, "VEC3", 34962, True),
                                      "NORMAL": add_acc(N, 5126, "VEC3", 34962)},
                       "indices": ia, "material": mat_names.index(mat)})
        meshes.append({"name": b["name"] + "_mesh", "primitives": ps})

    idx_of = {b["name"]: i + 1 for i, b in enumerate(bodies)}
    nodes.append({"name": "go2", "rotation": [-0.70710678, 0, 0, 0.70710678], "children": [1],
                  "extras": {"note": "z-up (MuJoCo) to y-up (glTF) wrapper; children are MuJoCo frames"}})
    for i, b in enumerate(bodies):
        w, x, y, z = b["quat"]
        n = {"name": b["name"], "mesh": i, "translation": b["pos"]}
        if (w, x, y, z) != (1, 0, 0, 0):
            n["rotation"] = [x, y, z, w]
        kids = [idx_of[c["name"]] for c in bodies if c["parent"] == b["name"]]
        if kids:
            n["children"] = kids
        if b["joint"]:
            n["extras"] = {"joint": b["joint"], "axis": b["axis"], "range": b["range"]}
        nodes.append(n)
    while len(buf) % 4:
        buf.append(0)
    gltf = {"asset": {"version": "2.0", "generator": "sinew build_go2.py",
                      "copyright": "Unitree Robotics / MuJoCo Menagerie, BSD-3-Clause"},
            "scene": 0, "scenes": [{"nodes": [0]}], "nodes": nodes, "meshes": meshes,
            "materials": gl_mats, "accessors": accs, "bufferViews": views,
            "buffers": [{"byteLength": len(buf)}]}
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    glb = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(buf))
    glb += struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(buf), 0x004E4942) + bytes(buf)
    (OUT / "go2.glb").write_bytes(glb)

    # ---- per-body OBJ + shared MTL (body-local MuJoCo frame, metres)
    with open(OUT / "go2.mtl", "w") as fm:
        for gm in gl_mats:
            c = gm["pbrMetallicRoughness"]["baseColorFactor"]
            srgb = np.where(np.array(c[:3]) <= 0.0031308, np.array(c[:3]) * 12.92,
                            1.055 * np.array(c[:3]) ** (1 / 2.4) - 0.055)
            fm.write(f"newmtl {gm['name']}\nKd {srgb[0]:.4f} {srgb[1]:.4f} {srgb[2]:.4f}\n"
                     f"Ks 0.2 0.2 0.2\nNs 40\nd {c[3]:.3f}\n\n")
    for b in bodies:
        lines = ["# Go2 body " + b["name"] + " (MuJoCo body frame, z-up, metres)", "mtllib go2.mtl",
                 "o " + b["name"]]
        off = 1
        for mat, V, N, F in prims[b["name"]]:
            lines += [f"v {a:.5f} {c:.5f} {d:.5f}" for a, c, d in V]
            lines += [f"vn {a:.4f} {c:.4f} {d:.4f}" for a, c, d in N]
            lines.append("usemtl " + mat)
            lines += [f"f {i+off}//{i+off} {j+off}//{j+off} {k+off}//{k+off}" for i, j, k in F]
            off += len(V)
        (OUT / f"{b['name']}.obj").write_text("\n".join(lines) + "\n")

    # ---- rig.json
    def base_z(q):  # FK: base height that puts the lowest foot sphere (r 0.022) on z=0
        bp = {b["name"]: np.array(b["pos"]) for b in bodies}
        lo = 0.0
        for leg in LEGS:
            qh, qt, qc = (q[JOINT_ORDER.index(f"{leg}_{p}")] for p in ("hip", "thigh", "calf"))
            foot = R.from_euler("y", qc).apply([-0.002, 0, -0.213]) + bp[f"{leg}_calf"]
            foot = R.from_euler("y", qt).apply(foot) + bp[f"{leg}_thigh"]
            foot = R.from_euler("x", qh).apply(foot) + bp[f"{leg}_hip"]
            lo = min(lo, foot[2])
        return round(-lo + 0.022, 3)

    stand = [0.0, 0.67, -1.3] * 4
    lie = [0.0, 1.36, -2.65] * 4
    rig = {
        "frame": "MuJoCo: z-up, x forward, y left, metres. GLB wraps base in node 'go2' rotated -90 deg about X (z-up -> y-up).",
        "quat_convention": "w,x,y,z",
        "bodies": [{"name": b["name"], "parent": b["parent"], "pos": b["pos"], "quat": b["quat"],
                    "joint": b["joint"], "axis": b["axis"], "range": b["range"]} for b in bodies],
        "joint_order": JOINT_ORDER,
        "joint_order_source": (
            "Unitree LowState motor_state[] order FR,FL,RR,RL x (hip,thigh,calf) = actuator order in "
            "unitree_mujoco unitree_robots/go2/go2.xml "
            "(https://raw.githubusercontent.com/unitreerobotics/unitree_mujoco/main/unitree_robots/go2/go2.xml), "
            "whose DDS bridge maps motor index i to actuator i. The unitree_sdk2 Go2 examples use indices 0-11 "
            "without names, so the SDK-side mapping is UNVERIFIED until checked on the dog."),
        "joint_body": {j: j for j in JOINT_ORDER},
        "poses": {
            "stand": {"q": stand, "base_z": base_z(stand), "source":
                      "unitree_sdk2 example/go2/go2_stand_example.cpp _targetPos_2 {0,0.67,-1.3}x4 "
                      "(https://raw.githubusercontent.com/unitreerobotics/unitree_sdk2/main/example/go2/go2_stand_example.cpp); "
                      "base_z by FK of this rig (feet on z=0)"},
            "home_mujoco": {"q": [home[3], home[4], home[5], home[0], home[1], home[2],
                                  home[9], home[10], home[11], home[6], home[7], home[8]] if home else None,
                            "base_z": 0.27, "source": "Menagerie go2.xml keyframe 'home' (qpos z 0.27, ctrl reordered FR-first)"},
            "lie": {"q": lie, "base_z": base_z(lie), "source":
                    "go2_stand_example.cpp _targetPos_1 {0,1.36,-2.65}x4 (folded legs, hip abduction zeroed); "
                    "base_z by FK of this rig; real lying height UNVERIFIED (belly may touch first)"},
        },
        "triangles": int(tri_out), "triangles_source": int(tri_src),
    }
    (OUT / "rig.json").write_text(json.dumps(rig, indent=1) + "\n")
    shutil.copy(SRC / "LICENSE", OUT / "LICENSE-go2-model.txt")
    print(f"tris {tri_src} -> {tri_out}; glb {len(glb)/1e6:.2f} MB")


if __name__ == "__main__":
    build()
