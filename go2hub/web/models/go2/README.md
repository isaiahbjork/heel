# Go2 model (lightweight, rigged)

Source: MuJoCo Menagerie `unitree_go2` (Unitree Robotics, BSD-3-Clause, `LICENSE-go2-model.txt`),
from https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go2 (go2.xml + assets/*.obj, 398k triangles, 27 MB).
Built by `../build_go2.py` (trimesh + pymeshlab quadric edge collapse, boundary + normal + topology preserving; each face's winding checked against the closest source face and flipped back if a collapse folded it; smooth normals split at 35 deg).
Visual geoms only; collision geoms dropped.

| file | what |
|---|---|
| `go2.glb` | 1.07 MB, 32,954 triangles, 4 materials (metal, black, white, gray from MJCF rgba, sRGB->linear) |
| `<body>.obj` + `go2.mtl` | same decimated geometry per body, in that body's local frame, for SceneKit |
| `rig.json` | body tree (pos, quat w,x,y,z), joint axis/range, joint_order (LowState motor order), poses |

## Frames
- MuJoCo: z up, x forward, y left, metres. Every body node's origin is its joint pivot (MuJoCo body frame).
- Joint motion = rotate the node about its local axis by q (radians): hip about x, thigh and calf about y.
  Zero q = legs straight down. Unitree signs: thigh +q swings the foot back/under, calf is negative (knee bent).
- GLB: node `go2` (root) rotates -90 deg about X to turn z-up into glTF y-up; its child `base` and below
  are pure MuJoCo frames. In a z-up scene (go2hub web) set `go2` rotation to identity.
- OBJ: MuJoCo body frame (z-up); apply rig.json pos/quat per body to assemble, wrap in a -90 deg X for y-up.
- Right-side thigh/calf use the Menagerie mirror meshes; right/rear hips use the MJCF geom quats (baked in).

## Joint order
`joint_order` in rig.json is the Unitree LowState `motor_state[]` order:
FR_hip, FR_thigh, FR_calf, FL_hip, FL_thigh, FL_calf, RR_hip, RR_thigh, RR_calf, RL_hip, RL_thigh, RL_calf.
Source: unitree_mujoco go2.xml actuator order (FR first). The SDK examples use bare indices, so the mapping on
the real Air is UNVERIFIED until checked with the dog on.
Body node for each joint: `FR_hip` joint -> node `FR_hip`, etc.
