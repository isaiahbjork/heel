"""Random yards for the Go2 search sim. World frame: x east, y north, metres, z up (the same as the dog's odom).

A yard = a back yard (walls on three sides, the house on the fourth, a patio along it) + a side yard running along
the house to a gate. Things stand along the walls (bins, barrel, trash can, plants, bags) the way they do in real
yards; the items (screwdriver, hammer) are hidden at random: in the gap behind a thing at a wall (the hard case the
dog has to line up for), at the foot of a plant, or out in the open.

    yard(seed) -> dict (json-able): walls, grounds, objects, items, start
"""
from __future__ import annotations

import math
import random

WALL_T = 0.2


def yard(seed: int = 0) -> dict:
    r = random.Random(seed)
    W = r.uniform(10.0, 14.0)  # back yard width (x)
    D = r.uniform(7.0, 10.0)  # back yard depth (y), house at y = D
    side_w = r.uniform(1.8, 2.6)  # side yard width
    side_L = r.uniform(9.0, 13.0)  # side yard length (north of the back yard)
    house_x1 = W - side_w  # the house's east wall; the side yard runs between it and the east boundary wall
    walls = []

    def wall(a, b, h, mat):
        walls.append({"a": [round(a[0], 3), round(a[1], 3)], "b": [round(b[0], 3), round(b[1], 3)], "h": h,
                      "mat": mat, "t": WALL_T})
    # boundary block walls: west, south, east (east runs on up the side yard)
    wall((0, 0), (0, D), 1.8, "block")
    wall((0, 0), (W, 0), 1.8, "block")
    wall((W, 0), (W, D + side_L), 1.8, "block")
    # the house: south face along the back yard (x 0 .. house_x1), east face along the side yard
    wall((0, D), (house_x1, D), 3.0, "stucco")
    wall((house_x1, D), (house_x1, D + side_L), 3.0, "stucco")
    # side yard end: block wall stub + gate (planks), against the house corner
    gate_w = min(1.2, side_w - 0.4)
    wall((house_x1, D + side_L), (house_x1 + 0.2, D + side_L), 1.8, "block")
    wall((house_x1 + 0.2, D + side_L), (house_x1 + 0.2 + gate_w, D + side_L), 1.75, "gate")
    wall((house_x1 + 0.2 + gate_w, D + side_L), (W, D + side_L), 1.8, "block")

    grounds = [{"poly": [[0, 0], [W, 0], [W, D + side_L], [house_x1, D + side_L], [house_x1, D], [0, D]],
                "mat": r.choice(["gravel", "pebbles"])},
               {"poly": [[0.5, D - 2.2], [house_x1 - 0.5, D - 2.2], [house_x1 - 0.5, D], [0.5, D]], "mat": "paving"}]

    objects = []

    def place(kind, x, y, yaw, radius, wallside=None):
        o = {"type": kind, "x": round(x, 3), "y": round(y, 3), "yaw": round(yaw, 3), "r": radius, "wall": wallside}
        o["wdir"] = list(_wall_dir(o, W, D, house_x1, side_L))
        objects.append(o)
    # side yard: wheelie bins + barrel against its two walls, one bin in the gate corner
    sx0, sx1 = house_x1 + WALL_T / 2, W - WALL_T / 2
    ys = sorted(r.sample([D + side_L * f for f in (0.35, 0.5, 0.62, 0.75)], 2))
    place("bin_blue", sx0 + r.uniform(0.32, 0.5), ys[1], -math.pi / 2 + r.uniform(-0.2, 0.2), 0.38, "west")
    place("barrel_03", sx1 - r.uniform(0.3, 0.42), ys[0] + r.uniform(-0.5, 0.5), 0.0, 0.3, "east")
    place("bin_black", sx1 - 0.42, D + side_L - 0.45, math.pi + r.uniform(-0.2, 0.2), 0.38, "corner")
    # back yard: plants and clutter along the three boundary walls
    spots = []
    for _ in range(r.randint(5, 8)):
        side = r.choice(["west", "south", "east_back"])
        if side == "west":
            spots.append(("west", 0.45, r.uniform(1.0, D - 2.8)))
        elif side == "south":
            spots.append(("south", r.uniform(1.0, W - 1.0), 0.45))
        else:
            spots.append(("east", W - 0.45, r.uniform(1.0, D - 1.0)))
    for side, x, y in spots:
        if any(math.hypot(x - o["x"], y - o["y"]) < 1.2 for o in objects):
            continue
        kind = r.choice(["fir_sapling", "fern_02", "crystalline_iceplant", "compost_bags", "metal_trash_can",
                         "fir_sapling"])
        place(kind, x, y, r.uniform(-math.pi, math.pi), {"compost_bags": 0.45, "metal_trash_can": 0.3}.get(kind, 0.5),
              side)
    place("garden_hose_wall_mounted_01", r.uniform(1.0, house_x1 - 1.0), D - 0.12, -math.pi / 2, 0.2, "house")

    # distractors on the ground: bark and dry sticks (look a bit like a handle from far)
    clutter = []
    for _ in range(r.randint(3, 7)):
        kind = r.choice(["bark_debris_01", "dry_branches_medium_01", "bark_debris_01"])
        if r.random() < 0.6 and objects:  # mostly near things, like real yard litter
            o = r.choice(objects)
            a = r.uniform(0, math.tau)
            x, y = o["x"] + (o["r"] + r.uniform(0.2, 0.8)) * math.cos(a), o["y"] + (o["r"] + r.uniform(0.2, 0.8)) * math.sin(a)
        else:
            x, y = r.uniform(0.6, W - 0.6), r.uniform(0.6, D - 0.6)
        x, y = min(max(x, 0.4), W - 0.4), max(y, 0.4)
        if y > D - 0.4:
            x, y = max(x, house_x1 + 0.4), min(y, D + side_L - 0.4)
        clutter.append({"type": kind, "x": round(x, 3), "y": round(y, 3), "yaw": round(r.uniform(-math.pi, math.pi), 3),
                        "s": round(r.uniform(0.5, 0.9), 2)})

    # items: each hidden at a random kind of spot
    items = []
    hard = [o for o in objects if o["wall"] in ("west", "east", "corner", "south") and o["type"] != "garden_hose_wall_mounted_01"]
    for kind in ("flathead_screwdriver", "cross_pein_hammer"):
        how = r.choices(["behind", "plant_foot", "open"], [0.6, 0.25, 0.15])[0]
        o = r.choice(hard) if hard else None
        if how == "behind" and o is not None:
            # on the ground between the thing and its wall, just off its side: seen only along the wall
            wx, wy = _wall_dir(o, W, D, house_x1, side_L)
            face = {"west": o["x"] - WALL_T / 2 if o["y"] < D else o["x"] - (house_x1 + WALL_T / 2),
                    "east": (W - WALL_T / 2) - o["x"], "corner": (W - WALL_T / 2) - o["x"],
                    "south": o["y"] - WALL_T / 2}.get(o["wall"], 0.3)
            toward = max(0.0, face - 0.09)  # 9 cm off the wall face
            side = r.choice([-1, 1]) * r.uniform(0.5 * o["r"], o["r"] + 0.15)
            x, y = o["x"] + wx * toward - wy * side, o["y"] + wy * toward + wx * side
        elif how == "plant_foot" and o is not None:
            a = r.uniform(0, math.tau)
            x, y = o["x"] + (o["r"] + 0.1) * math.cos(a), o["y"] + (o["r"] + 0.1) * math.sin(a)
        else:
            x, y = r.uniform(1.0, W - 1.0), r.uniform(1.0, D - 2.5)
        m = WALL_T / 2 + 0.08  # never inside a wall
        x, y = min(max(x, m), W - m), max(y, m)
        if y > D - m:  # north of the back yard = the side yard only
            x, y = max(x, house_x1 + m), min(y, D + side_L - m)
        items.append({"type": kind, "x": round(x, 3), "y": round(y, 3), "yaw": round(r.uniform(-math.pi, math.pi), 3),
                      "how": how, "near": o["type"] if o is not None and how != "open" else None})
    start = {"x": round(r.uniform(1.5, house_x1 - 1.5), 2), "y": round(D - 1.2, 2), "yaw": -math.pi / 2}
    return {"seed": seed, "size": [W, D + side_L], "walls": walls, "grounds": grounds, "objects": objects,
            "clutter": clutter, "items": items, "start": start,
            "ground_tint": r.choice(["#e2c2a8", "#d8b49a", "#e8cdb4"]), "stucco_tint": r.choice(["#e9d6bd", "#e3cfb2", "#efe0cb"])}


def _wall_dir(o, W, D, house_x1, side_L):
    """Unit vector from an object toward the wall it stands at."""
    return {"west": (-1.0, 0.0), "east": (1.0, 0.0), "south": (0.0, -1.0), "corner": (1.0, 0.0)}.get(o["wall"], (0.0, 1.0))


if __name__ == "__main__":
    import json
    import sys
    print(json.dumps(yard(int(sys.argv[1]) if len(sys.argv) > 1 else 0), indent=1))
